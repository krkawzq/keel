mod common;

use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::os::unix::process::ExitStatusExt;
use std::process::{Child, Command};
use std::time::{Duration, Instant};

use common::*;
use keel_link::{
    DialError, DownReason, EpId, Error, Incoming, Link, LinkAddr, PeerEvent, Retry, Watch,
};
use serde::{Deserialize, Serialize};

#[test]
fn close_session_finishes_calls_and_streams_then_reconnects() {
    for mode in WIRES {
        eprintln!("{mode:?}");
        let mut pair = Pair::new(mode);
        let links = [&pair.a, &pair.b];
        let b_peer = pair.a.peer("b");
        let a_peer = pair.b.peer("a");
        let (session, incarnation) = pair.a.session(b_peer).unwrap();
        let current = pair.a.session_probe(b_peer, Some((session, incarnation)));
        assert!(current());
        let (remote_session, _) = pair.b.session(a_peer).unwrap();
        pair.caller.watch(Watch::Peer(b_peer));
        pair.server.watch(Watch::Peer(a_peer));

        let id = pair
            .caller
            .call(pair.to_b, &RPC, 18, call_opts(None))
            .unwrap();
        let (_, responder) = request(&links, &mut pair.server).take(&RPC).unwrap();
        let tx = pair
            .caller
            .open_stream(pair.to_b, &STREAM, 19, stream_opts(4))
            .unwrap();
        let Incoming::StreamOpen(rx) = next(&links, &mut pair.server) else {
            panic!("expected stream open");
        };

        pair.a.close_session(b_peer);
        let (mut outcome, mut tx_end, mut rx_end, mut down, mut remote_down, mut up) =
            (0, 0, 0, 0, 0, None);
        drive_until(&links, "call, both stream ends, and reconnect", || {
            while let Some(event) = pair.caller.poll() {
                match event {
                    Incoming::Reply {
                        call,
                        result: Err(Error::PeerLost),
                    } if call == id => outcome += 1,
                    Incoming::StreamEnd {
                        stream,
                        result: Err(Error::PeerLost),
                    } if stream == tx.id() => tx_end += 1,
                    Incoming::Peer(PeerEvent::Down {
                        peer,
                        session: old,
                        reason: DownReason::Local,
                    }) if peer == b_peer && old == session => down += 1,
                    Incoming::Peer(PeerEvent::Up {
                        peer,
                        session: new,
                        incarnation: this,
                        ..
                    }) if peer == b_peer && this == incarnation => {
                        assert!(up.replace(new).is_none());
                        assert_ne!(new, session);
                    }
                    other => panic!("unexpected caller event: {other:?}"),
                }
            }
            while let Some(event) = pair.server.poll() {
                match event {
                    Incoming::StreamEnd {
                        stream,
                        result: Err(Error::PeerLost),
                    } if stream == rx.id() => rx_end += 1,
                    Incoming::Peer(PeerEvent::Down { peer, session, .. })
                        if peer == a_peer && session == remote_session =>
                    {
                        remote_down += 1
                    }
                    Incoming::Peer(PeerEvent::Up { peer, session, .. })
                        if peer == a_peer && session != remote_session => {}
                    other => panic!("unexpected server event: {other:?}"),
                }
            }
            (outcome > 0
                && tx_end > 0
                && rx_end > 0
                && down > 0
                && remote_down > 0
                && up.is_some()
                && connected(&pair.a, &pair.b))
            .then_some(())
        });
        assert_eq!(
            (outcome, tx_end, rx_end, down, remote_down),
            (1, 1, 1, 1, 1)
        );
        assert_eq!(pair.a.session(b_peer).unwrap().0, up.unwrap());
        assert!(!current());
        assert!(!pair.a.close_session_if(b_peer, (session, incarnation)));
        assert_eq!(pair.a.session(b_peer).unwrap().0, up.unwrap());

        assert!(matches!(
            pair.caller.send(
                keel_link::Target::Session(pair.to_b, session),
                &NOTICE,
                20,
                send_opts(),
            ),
            Err(Error::PeerLost)
        ));
        let _ = responder.reply(20);
        pair.server
            .send(pair.to_a, &NOTICE, 21, send_opts())
            .unwrap();
        assert_eq!(notice(&links, &mut pair.caller), 21);
        assert!(pair.caller.poll().is_none());
    }
}

const CHILD_ADDR: &str = "KEEL_LINK_FAULT_CHILD_ADDR";

struct ChildPeer(Child);

impl ChildPeer {
    fn spawn(addr: &LinkAddr) -> Self {
        Self(
            Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "child_peer", "--test-threads=1"])
                .env(CHILD_ADDR, addr.to_string())
                .spawn()
                .unwrap(),
        )
    }

    fn kill(&mut self) {
        self.0.kill().unwrap();
        assert_eq!(self.0.wait().unwrap().signal(), Some(libc::SIGKILL));
    }
}

impl Drop for ChildPeer {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn child_peer() {
    let Ok(addr) = std::env::var(CHILD_ADDR) else {
        return;
    };
    let child = Link::new(config(Mode::Local, "child", &SocketDir::new())).unwrap();
    let mut service = endpoint(&child, "service", 0, false);
    dial_addr(&child, "parent", addr.parse().unwrap(), retry());
    let mut held = Vec::new();
    let deadline = Instant::now() + 3 * TIMEOUT;
    while Instant::now() < deadline {
        child.poll();
        while let Some(event) = service.poll() {
            let Incoming::Request(req) = event else {
                panic!("unexpected child event: {event:?}");
            };
            let to = req.from();
            let (value, responder) = req.take(&RPC).unwrap();
            held.push(responder);
            service.send(to, &NOTICE, value, send_opts()).unwrap();
        }
        std::thread::sleep(Duration::from_micros(300));
    }
    panic!("parent did not terminate child peer");
}

#[test]
fn killed_process_loses_session_and_new_process_changes_incarnation() {
    let dir = SocketDir::new();
    let parent = Link::new(config(Mode::Tcp, "parent", &dir)).unwrap();
    let mut client = endpoint(&parent, "client", 0, false);
    let peer = parent.peer("child");
    client.watch(Watch::Peer(peer));
    let addr = parent.local_addr().unwrap();
    let mut child = ChildPeer::spawn(&addr);

    let Incoming::Peer(PeerEvent::Up {
        peer: p,
        session,
        incarnation,
        ..
    }) = next(&[&parent], &mut client)
    else {
        panic!("expected child peer Up");
    };
    assert_eq!(p, peer);
    let to = remote(&parent, "child", "service");
    let id = client.call(to, &RPC, 101, call_opts(None)).unwrap();
    assert_eq!(notice(&[&parent], &mut client), 101);
    child.kill();

    let (mut down, mut ended) = (false, false);
    drive_until(&[&parent], "child Down and call outcome", || {
        while let Some(event) = client.poll() {
            match event {
                Incoming::Reply {
                    call,
                    result: Err(Error::PeerLost),
                } if call == id => {
                    assert!(!ended);
                    ended = true;
                }
                Incoming::Peer(PeerEvent::Down {
                    peer: p,
                    session: s,
                    ..
                }) if p == peer && s == session => {
                    assert!(!down);
                    down = true;
                }
                other => panic!("unexpected client event: {other:?}"),
            }
        }
        (down && ended).then_some(())
    });
    assert!(parent.session(peer).is_none());

    let mut new_child = ChildPeer::spawn(&addr);
    let Incoming::Peer(PeerEvent::Up {
        peer: p,
        session: new,
        incarnation: this,
        ..
    }) = next(&[&parent], &mut client)
    else {
        panic!("expected replacement child peer Up");
    };
    assert_eq!(p, peer);
    assert_ne!(new, session);
    assert_ne!(this, incarnation);
    assert_eq!(parent.session(peer), Some((new, this)));
    new_child.kill();
}

#[derive(Debug, Serialize, Deserialize)]
struct Hello {
    magic: u64,
    major: u16,
    minor: u16,
    name: String,
    incarnation: u64,
    services: Vec<(String, u64)>,
    features: u64,
}

fn frame(kind: u8, src: u64, dst: u64, method: u64, corr: u64, body: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(56 + body.len());
    bytes.extend_from_slice(&u32::try_from(body.len()).unwrap().to_le_bytes());
    bytes.extend_from_slice(&[kind, 0, 0, 0]);
    for word in [src, dst, method, corr, 0, 0] {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes.extend_from_slice(body);
    bytes
}

fn hello(major: u16, magic: u64) -> Vec<u8> {
    let body = postcard::to_allocvec(&Hello {
        magic,
        major,
        minor: 0,
        name: "raw".into(),
        incarnation: 53,
        services: Vec::new(),
        features: 0,
    })
    .unwrap();
    frame(13, 0, 0, 1, 0, &body)
}

fn data(kind: u8, method: u64, corr: u64, body: &[u8]) -> Vec<u8> {
    frame(
        kind,
        EpId::of("raw").0,
        EpId::of("server").0,
        method,
        corr,
        body,
    )
}

const MAGIC: u64 = u64::from_le_bytes(*b"KEEL-L01");

fn raw_connect(link: &Link) -> TcpStream {
    let Some(LinkAddr::Tcp(addr)) = link.local_addr() else {
        panic!("expected TCP listener");
    };
    let stream = TcpStream::connect(addr).unwrap();
    stream.set_nodelay(true).unwrap();
    stream.set_write_timeout(Some(TIMEOUT)).unwrap();
    stream
}

#[test]
fn split_and_coalesced_frames_keep_order_and_codec_failures_keep_session() {
    let mut pair = Pair::new(Mode::Tcp);
    let mut raw = raw_connect(&pair.b);
    let raw_peer = pair.b.peer("raw");
    let links = [&pair.a, &pair.b];
    for byte in hello(1, MAGIC) {
        raw.write_all(&[byte]).unwrap();
        pair.b.poll();
    }
    drive_until(&links, "raw handshake", || pair.b.session(raw_peer));
    let send = |n| data(1, NOTICE.id().0, 0, &postcard::to_allocvec(&n).unwrap());
    let first = send(1_u64);
    for (offset, byte) in first.iter().enumerate() {
        raw.write_all(&[*byte]).unwrap();
        pair.b.poll();
        if offset + 1 < first.len() {
            assert!(pair.server.poll().is_none(), "partial frame was delivered");
        }
    }
    let mut bad_body = postcard::to_allocvec(&2_u64).unwrap();
    bad_body.push(0);
    let batch = [data(1, NOTICE.id().0, 0, &bad_body), send(3), send(4)].concat();
    raw.write_all(&batch).unwrap();
    assert_eq!(notice(&links, &mut pair.server), 1);
    let Incoming::Message(bad) = next(&links, &mut pair.server) else {
        panic!("expected envelope holding invalid body");
    };
    assert!(matches!(bad.take(&NOTICE), Err(Error::Codec)));
    assert_eq!(notice(&links, &mut pair.server), 3);
    assert_eq!(notice(&links, &mut pair.server), 4);
    assert!(pair.b.session(raw_peer).is_some());
}

fn read_to_disconnect(raw: &mut TcpStream, links: &[&Link]) -> Vec<u8> {
    raw.set_nonblocking(true).unwrap();
    let mut received = Vec::new();
    let mut buf = [0; 2048];
    drive_until(links, "TCP disconnect", || {
        match raw.read(&mut buf) {
            Ok(0) => return Some(()),
            Ok(n) => received.extend_from_slice(&buf[..n]),
            Err(error) if error.kind() == io::ErrorKind::ConnectionReset => return Some(()),
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {}
            Err(error) => panic!("raw TCP read: {error}"),
        }
        None
    });
    received
}

#[test]
fn invalid_frames_close_only_the_offending_connection() {
    let mut pair = Pair::with_config(Mode::Tcp, |_, b| {
        b.limits.max_body = 1024;
        b.session_timeout = 2 * TIMEOUT;
    });
    let raw_peer = pair.b.peer("raw");
    pair.server.watch(Watch::Peer(raw_peer));
    let links = [&pair.a, &pair.b];
    let normal = data(1, NOTICE.id().0, 0, &[8]);
    let mut too_long = frame(1, 0, 0, NOTICE.id().0, 0, &[]);
    too_long[..4].copy_from_slice(&1025_u32.to_le_bytes());
    let mut reserved = normal.clone();
    reserved[7] = 1;
    let mut flags = normal.clone();
    flags[5] = 1;
    let mut priority = normal.clone();
    priority[6] = 2;
    let mut premature = normal[..56].to_vec();
    premature[..4].copy_from_slice(&1024_u32.to_le_bytes());

    for (name, malformed, established) in [
        ("data before handshake", normal, false),
        ("data header before handshake", premature, false),
        ("bad magic", hello(1, 0), false),
        (
            "incompatible identity",
            hello(1, u64::from_le_bytes(*b"KEELLINK")),
            false,
        ),
        ("different major version", hello(2, MAGIC), false),
        ("oversized length", too_long, true),
        ("unknown kind", frame(255, 0, 0, 0, 0, &[]), true),
        ("reserved byte", reserved, true),
        ("flags", flags, true),
        ("priority", priority, true),
        ("second hello", hello(1, MAGIC), true),
        (
            "short stream open",
            data(6, STREAM.id().0, 1, &[0; 3]),
            true,
        ),
        ("short credit", data(10, STREAM.id().0, 1, &[0; 3]), true),
        ("long credit", data(10, STREAM.id().0, 1, &[0; 5]), true),
        ("nonempty cancel", data(5, RPC.id().0, 1, &[0]), true),
        ("nonempty ping", data(11, 0, 0, &[0]), true),
        ("nonempty pong", data(12, 0, 0, &[0]), true),
        ("nonempty bye", data(13, 5, 0, &[0]), true),
    ] {
        eprintln!("{name}");
        let mut raw = raw_connect(&pair.b);
        let session = if established {
            raw.write_all(&hello(1, MAGIC)).unwrap();
            let Incoming::Peer(PeerEvent::Up { peer, session, .. }) =
                next(&links, &mut pair.server)
            else {
                panic!("expected raw peer Up");
            };
            assert_eq!(peer, raw_peer);
            Some(session)
        } else {
            None
        };
        let errors = pair.b.stats().protocol_errors;
        raw.write_all(&malformed).unwrap();
        let received = read_to_disconnect(&mut raw, &links);
        if let Some(session) = session {
            assert!(matches!(
                next(&links, &mut pair.server),
                Incoming::Peer(PeerEvent::Down { peer, session: old, reason: DownReason::Protocol })
                    if peer == raw_peer && old == session
            ));
            assert_eq!(pair.b.stats().protocol_errors, errors + 1);
        }
        if name == "different major version" {
            assert!(received.len() >= 57, "missing version Reject");
            assert_eq!(received[4], 13);
            assert_eq!(&received[24..32], &3_u64.to_le_bytes());
            assert_eq!(received[56], 0);
        }
        assert!(pair.b.session(raw_peer).is_none());
        pair.caller
            .send(pair.to_b, &NOTICE, 99, send_opts())
            .unwrap();
        assert_eq!(notice(&links, &mut pair.server), 99);
    }
}

#[test]
fn slow_consumer_drives_tcp_backpressure_and_resumes() {
    let mut pair = Pair::with_config(Mode::Tcp, |a, b| {
        a.limits.send_high_water = 256 << 10;
        b.limits.recv_buffered = 96 << 10;
        a.session_timeout = 2 * TIMEOUT;
        b.session_timeout = 2 * TIMEOUT;
    });
    let links = [&pair.a, &pair.b];
    let size = 64 << 10;
    let mut accepted = 0;
    for n in 0..512 {
        pair.a.poll();
        pair.b.poll();
        match pair
            .caller
            .send(pair.to_b, &BLOB, vec![n as u8; size], send_opts())
        {
            Ok(()) => accepted += 1,
            Err(Error::Full) => break,
            Err(error) => panic!("unexpected backpressure error: {error:?}"),
        }
    }
    assert!(
        (3..512).contains(&accepted),
        "expected TCP backpressure after {accepted} sends"
    );
    drive_until(&links, "receive high-water mark", || {
        (pair.b.stats().recv_buffered >= 96 << 10).then_some(())
    });
    let pending = pair.server.pending();
    drive_for(&links, Duration::from_millis(20));
    assert_eq!(pair.server.pending(), pending);

    let mut delivered = 0;
    drive_until(&links, "all accepted blobs", || {
        while let Some(event) = pair.server.poll() {
            let Incoming::Message(message) = event else {
                panic!("unexpected backlog event: {event:?}");
            };
            assert!(delivered < accepted, "duplicate backlog message");
            let bytes = message.take(&BLOB).unwrap();
            assert_eq!(bytes.len(), size);
            assert!(bytes.iter().all(|&byte| byte == delivered as u8));
            delivered += 1;
        }
        (delivered == accepted).then_some(())
    });
    assert_eq!(pair.b.stats().recv_buffered, 0);
    pair.caller
        .send(pair.to_b, &NOTICE, 123, send_opts())
        .unwrap();
    assert_eq!(notice(&links, &mut pair.server), 123);
}

#[test]
fn new_incarnation_replaces_live_session() {
    for mode in WIRES {
        eprintln!("{mode:?}");
        let mut pair = Pair::new(mode);
        let peer = pair.b.peer("a");
        pair.server.watch(Watch::Peer(peer));
        let (old, previous_incarnation) = pair.b.session(peer).unwrap();
        let mut new_config = config(mode, "a", &pair.dir);
        new_config.listen = None;
        let restarted = Link::new(new_config).unwrap();
        assert_ne!(restarted.incarnation(), previous_incarnation);
        dial(&restarted, &pair.b, retry());

        // Keep the old Link alive without repolling it so the old connection is still present.
        let links = [&pair.b, &restarted];
        assert!(matches!(
            next(&links, &mut pair.server),
            Incoming::Peer(PeerEvent::Down { peer: p, session, reason: DownReason::Restarted })
                if p == peer && session == old
        ));
        assert!(matches!(
            next(&links, &mut pair.server),
            Incoming::Peer(PeerEvent::Up { peer: p, session, incarnation, .. })
                if p == peer && session != old && incarnation == restarted.incarnation()
        ));
    }
}

#[test]
fn simultaneous_dial_has_one_stable_session() {
    for mode in WIRES {
        for round in 0..8 {
            eprintln!("{mode:?} round {round}");
            let dir = SocketDir::new();
            let a = Link::new(config(mode, "a", &dir)).unwrap();
            let b = Link::new(config(mode, "b", &dir)).unwrap();
            let mut a_watch = endpoint(&a, "watcher", 0, false);
            let mut b_watch = endpoint(&b, "watcher", 0, false);
            a_watch.watch(Watch::All);
            b_watch.watch(Watch::All);
            dial(&a, &b, retry());
            dial(&b, &a, retry());
            let links = if round % 2 == 0 { [&a, &b] } else { [&b, &a] };
            for (link, other, watch) in [(&a, &b, &mut a_watch), (&b, &a, &mut b_watch)] {
                let expected = link.peer(other.name());
                assert!(matches!(
                    next(&links, watch),
                    Incoming::Peer(PeerEvent::Up { peer, incarnation, .. })
                        if peer == expected && incarnation == other.incarnation()
                ));
            }
            let a_session = a.session(a.peer("b")).unwrap();
            let b_session = b.session(b.peer("a")).unwrap();
            drive_for(&links, Duration::from_millis(60));
            assert_eq!(a.session(a.peer("b")), Some(a_session));
            assert_eq!(b.session(b.peer("a")), Some(b_session));
            assert!(a_watch.poll().is_none());
            assert!(b_watch.poll().is_none());
            assert_eq!((a.stats().sessions_up, b.stats().sessions_up), (1, 1));
            assert_eq!((a.stats().sessions_down, b.stats().sessions_down), (0, 0));
        }
    }
}

#[test]
fn name_mismatch_and_exhausted_backoff_give_up() {
    let dir = SocketDir::new();
    let a = Link::new(config(Mode::Local, "a", &dir)).unwrap();
    let b = Link::new(config(Mode::Unix, "actual", &dir)).unwrap();
    let mut watch = endpoint(&a, "watcher", 0, false);
    watch.watch(Watch::All);
    let peer = a.peer("expected");
    dial_addr(&a, "expected", b.local_addr().unwrap(), Retry::Never);
    let links = [&a, &b];
    assert!(matches!(
        next(&links, &mut watch),
        Incoming::Peer(PeerEvent::GaveUp { peer: p, reason: DialError::NameMismatch }) if p == peer
    ));
    assert!(a.session(peer).is_none());

    let peer = a.peer("missing");
    let failures = a.stats().dial_failures;
    dial_addr(
        &a,
        "missing",
        Mode::Unix.listen(&dir, "missing").unwrap(),
        Retry::Backoff {
            initial: Duration::from_millis(10),
            max: Duration::from_millis(30),
            attempts: Some(3),
        },
    );
    assert!(matches!(
        next(&links, &mut watch),
        Incoming::Peer(PeerEvent::GaveUp { peer: p, reason: DialError::Io(_) }) if p == peer
    ));
    let final_failures = a.stats().dial_failures;
    assert!(final_failures >= failures + 2);
    drive_for(&links, Duration::from_millis(100));
    assert_eq!(a.stats().dial_failures, final_failures);
    assert!(watch.poll().is_none());
}

#[test]
fn heartbeat_times_out_a_stalled_peer() {
    let mut pair = Pair::with_config(Mode::Tcp, |a, b| {
        a.heartbeat = Duration::from_millis(25);
        a.session_timeout = Duration::from_millis(450);
        b.heartbeat = a.heartbeat;
        b.session_timeout = a.session_timeout;
    });
    let peer = pair.a.peer("b");
    pair.a.undial(peer);
    pair.caller.watch(Watch::Peer(peer));
    let (session, _) = pair.a.session(peer).unwrap();
    assert!(matches!(
        next(&[&pair.a], &mut pair.caller),
        Incoming::Peer(PeerEvent::Down { peer: p, session: s, reason: DownReason::Timeout })
            if p == peer && s == session
    ));
    assert!(pair.a.session(peer).is_none());
}

#[test]
fn open_stream_rejects_zero_credit() {
    let pair = Pair::new(Mode::Local);
    let err = pair
        .caller
        .open_stream(pair.to_b, &STREAM, 1u64, stream_opts(0))
        .unwrap_err();
    assert!(
        matches!(err, Error::Io(ref io_err) if io_err.kind() == std::io::ErrorKind::InvalidInput),
        "expected InvalidInput error for zero stream credit, got {err:?}"
    );
}

#[test]
fn max_peers_rejects_unknown_incoming_handshakes_without_growing_peer_table() {
    let dir = SocketDir::new();
    let server = Link::new(config(Mode::Unix, "server", &dir).with_max_peers(1)).unwrap();
    let server_addr = server.local_addr().unwrap();

    let c1 = Link::new(config(Mode::Unix, "client-1", &dir)).unwrap();
    let mut w1 = endpoint(&c1, "w1", 0, false);
    w1.watch(Watch::All);
    dial_addr(&c1, "server", server_addr.clone(), Retry::Never);
    let p1 = c1.peer("server");
    assert!(matches!(
        next(&[&server, &c1], &mut w1),
        Incoming::Peer(PeerEvent::Up { peer, .. }) if peer == p1
    ));
    assert_eq!(server.peer_count(), 1);

    // Second unknown peer exceeds max_peers=1 and must be rejected without growing server's peer table.
    let c2 = Link::new(config(Mode::Unix, "client-2", &dir)).unwrap();
    let mut w2 = endpoint(&c2, "w2", 0, false);
    w2.watch(Watch::All);
    dial_addr(&c2, "server", server_addr, Retry::Never);
    let p2 = c2.peer("server");
    assert!(matches!(
        next(&[&server, &c2], &mut w2),
        Incoming::Peer(PeerEvent::GaveUp { peer, reason: DialError::Protocol }) if peer == p2
    ));
    assert_eq!(server.peer_count(), 1);
}

#[test]
fn empty_messages_pause_and_resume_receiving() {
    const EMPTY: keel_link::Message<()> = keel_link::Message::new("empty", 1);
    for mode in WIRES {
        let mut pair = Pair::with_config(mode, |_, b| b.limits.recv_buffered = 64);
        let links = [&pair.a, &pair.b];
        for _ in 0..12 {
            pair.caller
                .send(pair.to_b, &EMPTY, (), send_opts())
                .unwrap();
        }
        drive_until(&links, "first empty message", || {
            (pair.server.pending() != 0).then_some(())
        });
        assert!(pair.b.stats().recv_buffered > 64);
        assert_eq!(pair.server.pending(), 1);
        for _ in 0..12 {
            let Incoming::Message(msg) = next(&links, &mut pair.server) else {
                panic!()
            };
            msg.take(&EMPTY).unwrap();
        }
        assert_eq!(pair.b.stats().recv_buffered, 0);
    }
}

#[test]
fn peer_close_drains_accepted_frames_under_backpressure() {
    for mode in WIRES {
        let mut pair = Pair::with_config(mode, |_, b| b.limits.recv_buffered = 64);
        pair.a.undial(pair.to_b.peer);
        pair.server.watch(Watch::Peer(pair.to_a.peer));
        let _ = pair.b.wait_fd();
        for n in 0..200 {
            pair.caller
                .send(
                    pair.to_b,
                    &NOTICE,
                    n,
                    keel_link::SendOpts {
                        flush: keel_link::Flush::Defer,
                        ..send_opts()
                    },
                )
                .unwrap();
        }
        pair.a.flush();
        assert_eq!(pair.a.stats().sessions[0].normal_queued, 0);
        pair.a.close_session(pair.to_b.peer);
        let links = [&pair.b];
        drive_until(&links, "first queued frame", || {
            (pair.server.pending() > 0).then_some(())
        });
        assert_eq!(pair.server.pending(), 1, "{mode:?}");
        for n in 0..200 {
            assert_eq!(notice(&links, &mut pair.server), n, "{mode:?}");
        }
        assert!(matches!(
            next(&links, &mut pair.server),
            Incoming::Peer(PeerEvent::Down {
                reason: DownReason::Closed,
                ..
            })
        ));
        assert!(pair.server.poll().is_none());
        assert_eq!(pair.b.stats().recv_buffered, 0);
    }
}

#[test]
fn partial_bodies_leave_other_connections_responsive() {
    enum Outcome {
        Complete,
        Abort,
        CancelWaiter,
    }
    for outcome in [Outcome::Complete, Outcome::Abort, Outcome::CancelWaiter] {
        let mut pair = Pair::with_config(Mode::Tcp, |_, b| {
            b.limits.max_body = 32 << 10;
            b.limits.recv_buffered = 32 << 10;
        });
        let c = Link::new(config(Mode::Tcp, "control", &pair.dir)).unwrap();
        let control = endpoint(&c, "control", 0, false);
        let links = [&pair.a, &pair.b, &c];
        dial(&c, &pair.b, Retry::Never);
        let mut raw = raw_connect(&pair.b);
        let peer = pair.b.peer("raw");
        raw.write_all(&hello(1, MAGIC)).unwrap();
        drive_until(&links, "three sessions", || {
            (pair.b.session(peer).is_some() && connected(&c, &pair.b)).then_some(())
        });

        let first = vec![1u8; 24 << 10];
        let bytes = data(1, BLOB.id().0, 0, &postcard::to_allocvec(&first).unwrap());
        raw.write_all(&bytes[..4096]).unwrap();
        drive_until(&links, "assembly reservation", || {
            (pair.b.receive_pressure().assembly_reserved != 0).then_some(())
        });
        let second = vec![2u8; 24 << 10];
        pair.caller
            .send(pair.to_b, &BLOB, second.clone(), send_opts())
            .unwrap();
        drive_until(&links, "second body queued", || {
            (pair.b.receive_pressure().waiting_connections == 1).then_some(())
        });
        let pressure = pair.b.receive_pressure();
        assert_eq!(pressure.assembly_limit, 32 << 10);
        assert_eq!(pressure.assembly_reserved, bytes.len() - 56);
        assert!(!pressure.paused);
        assert_eq!(pair.server.pending(), 0);
        control
            .send(remote(&c, "b", "server"), &NOTICE, 42, send_opts())
            .unwrap();
        assert_eq!(notice(&links, &mut pair.server), 42);
        match outcome {
            Outcome::Complete => {
                raw.write_all(&bytes[4096..]).unwrap();
                let Incoming::Message(msg) = next(&links, &mut pair.server) else {
                    panic!()
                };
                assert_eq!(msg.take(&BLOB).unwrap(), first);
            }
            Outcome::Abort => pair.b.close_session(peer),
            Outcome::CancelWaiter => {
                pair.b.close_session(pair.to_a.peer);
                let pressure = pair.b.receive_pressure();
                assert_eq!(pressure.waiting_connections, 0);
                assert_eq!(pressure.assembly_reserved, bytes.len() - 56);
                pair.b.close_session(peer);
                assert_eq!(pair.b.receive_pressure().assembly_reserved, 0);
                continue;
            }
        }
        let Incoming::Message(msg) = next(&links, &mut pair.server) else {
            panic!()
        };
        assert_eq!(msg.take(&BLOB).unwrap(), second);
        let pressure = pair.b.receive_pressure();
        assert_eq!(pressure.buffered, 0);
        assert_eq!(pressure.assembly_reserved, 0);
        assert_eq!(pressure.waiting_connections, 0);
    }
}

#[test]
fn single_large_body_can_exceed_delivery_watermark() {
    for mode in WIRES {
        let mut pair = Pair::with_config(mode, |_, b| {
            b.limits.max_body = 64 << 10;
            b.limits.recv_buffered = 1024;
        });
        let links = [&pair.a, &pair.b];
        let body = vec![3; 60 << 10];
        pair.caller
            .send(pair.to_b, &BLOB, body.clone(), send_opts())
            .unwrap();
        pair.caller
            .send(pair.to_b, &NOTICE, 12, send_opts())
            .unwrap();
        let Incoming::Message(message) = next(&links, &mut pair.server) else {
            panic!()
        };
        let pressure = pair.b.receive_pressure();
        assert!(pressure.paused);
        assert_eq!(pressure.assembly_limit, 64 << 10);
        assert_eq!(pressure.assembly_reserved, 0);
        assert_eq!(message.take(&BLOB).unwrap(), body);
        assert_eq!(notice(&links, &mut pair.server), 12);
        assert!(!pair.b.receive_pressure().paused);
    }
}

#[test]
fn bulk_reply_overflow_is_scoped_to_the_call_and_keeps_control_alive() {
    const PIXELS: keel_link::Method<u64, Vec<u8>> = keel_link::Method::new("test.pixels", 1);
    for mode in WIRES {
        let mut pair = Pair::with_config(mode, |_, b| {
            b.limits.send_high_water = 128 << 10;
            b.limits.urgent_limit = 16 << 10;
        });
        let links = [&pair.a, &pair.b];
        let session = pair.a.session(pair.a.peer("b")).unwrap();
        for (len, full) in [(256 << 10, true), (96 << 10, false)] {
            let id = pair
                .caller
                .call(pair.to_b, &PIXELS, 1, call_opts(None))
                .unwrap();
            let (_, responder) = request(&links, &mut pair.server).take(&PIXELS).unwrap();
            let sent = responder.reply_bulk(vec![9; len]);
            let answer = reply(&links, &mut pair.caller, id);
            if full {
                assert!(matches!(sent, Err(Error::Full)));
                assert!(matches!(answer, Err(Error::Full)));
            } else {
                sent.unwrap();
                assert_eq!(answer.unwrap().take(&PIXELS).unwrap(), vec![9; len]);
            }
            let control = pair
                .caller
                .call(pair.to_b, &RPC, 7, call_opts(None))
                .unwrap();
            let (_, responder) = request(&links, &mut pair.server).take(&RPC).unwrap();
            responder.reply(8).unwrap();
            assert_eq!(
                reply(&links, &mut pair.caller, control)
                    .unwrap()
                    .take(&RPC)
                    .unwrap(),
                8
            );
            assert_eq!(pair.a.session(pair.a.peer("b")), Some(session));
        }
    }
}

#[test]
fn slow_reader_keeps_bulk_replies_bounded_while_control_completes() {
    const DATA: keel_link::Method<u64, Vec<u8>> = keel_link::Method::new("test.rasters", 1);
    let mut pair = Pair::with_config(Mode::Tcp, |a, b| {
        a.session_timeout = 4 * TIMEOUT;
        b.session_timeout = 4 * TIMEOUT;
        b.limits.send_high_water = 2 << 20;
        b.limits.urgent_limit = 32 << 10;
    });
    let links = [&pair.a, &pair.b];
    let session = pair.a.session(pair.a.peer("b")).unwrap();
    let mut calls = std::collections::HashMap::new();
    for i in 0..64 {
        let id = pair
            .caller
            .call(pair.to_b, &DATA, i, call_opts(None))
            .unwrap();
        calls.insert(id, (i as u8, false));
    }
    let ping = pair
        .caller
        .call(pair.to_b, &RPC, 0, call_opts(None))
        .unwrap();
    let replies: Vec<_> = (0..64)
        .map(|_| request(&links, &mut pair.server).take(&DATA).unwrap())
        .collect();
    let (_, control) = request(&links, &mut pair.server).take(&RPC).unwrap();
    // Hold the receiver until the writer has filled the socket and its normal queue.
    let mut accepted = 0;
    for (i, responder) in replies {
        match responder.reply_bulk(vec![i as u8; 256 << 10]) {
            Ok(()) => {
                accepted += 1;
                calls
                    .values_mut()
                    .find(|(value, _)| *value == i as u8)
                    .unwrap()
                    .1 = true;
            }
            Err(Error::Full) => {}
            Err(err) => panic!("bulk reply: {err}"),
        }
    }
    assert!((1..64).contains(&accepted));
    control.reply(42).unwrap();
    let mut seen_ping = false;
    for _ in 0..65 {
        let Incoming::Reply { call, result } = next(&links, &mut pair.caller) else {
            panic!("expected correlated reply");
        };
        if call == ping {
            assert_eq!(result.unwrap().take(&RPC).unwrap(), 42);
            seen_ping = true;
        } else {
            let (i, accepted) = calls.remove(&call).unwrap();
            if accepted {
                assert_eq!(result.unwrap().take(&DATA).unwrap(), vec![i; 256 << 10]);
            } else {
                assert!(matches!(result, Err(Error::Full)));
            }
        }
    }
    assert!(seen_ping && calls.is_empty());
    assert_eq!(pair.a.session(pair.a.peer("b")), Some(session));
}

#[test]
fn heartbeat_accepts_fragment_progress_but_expires_idle_assembly() {
    let mut pair = Pair::with_config(Mode::Tcp, |_, b| {
        b.heartbeat = Duration::from_millis(30);
        b.session_timeout = Duration::from_millis(450);
    });
    let links = [&pair.a, &pair.b];
    let mut raw = raw_connect(&pair.b);
    let peer = pair.b.peer("raw");
    raw.write_all(&hello(1, MAGIC)).unwrap();
    let session = drive_until(&links, "raw handshake", || pair.b.session(peer));
    let value = vec![7u8; 32 << 10];
    let body = data(1, BLOB.id().0, 0, &postcard::to_allocvec(&value).unwrap());
    for chunk in body.chunks(4096) {
        raw.write_all(chunk).unwrap();
        drive_for(&links, Duration::from_millis(80));
        assert_eq!(pair.b.session(peer), Some(session));
    }
    let Incoming::Message(msg) = next(&links, &mut pair.server) else {
        panic!("expected an assembled frame");
    };
    assert_eq!(msg.take(&BLOB).unwrap(), value);

    raw.write_all(&body[..4096]).unwrap();
    drive_until(&links, "incomplete body", || {
        (pair.b.receive_pressure().assembly_reserved > 0).then_some(())
    });
    drive_until(&links, "idle body expired", || {
        pair.b.session(peer).is_none().then_some(())
    });
    assert_eq!(pair.b.receive_pressure().assembly_reserved, 0);
}

#[test]
fn heartbeat_does_not_disconnect_an_urgent_writer_under_pressure() {
    let mut pair = Pair::with_config(Mode::Unix, |a, _| {
        a.heartbeat = Duration::from_millis(25);
        a.limits.urgent_limit = 64;
    });
    let session = pair.a.session(pair.to_b.peer).unwrap();
    let value = vec![5u8; 2 << 20];
    pair.caller
        .send(
            pair.to_b,
            &BLOB,
            value.clone(),
            keel_link::SendOpts {
                prio: keel_link::Prio::Urgent,
                flush: keel_link::Flush::Now,
            },
        )
        .unwrap();
    assert!(pair.a.stats().sessions[0].urgent_queued > 64);
    drive_for(&[&pair.a], Duration::from_millis(120));
    assert_eq!(pair.a.session(pair.to_b.peer), Some(session));
    let links = [&pair.a, &pair.b];
    let Incoming::Message(msg) = next(&links, &mut pair.server) else {
        panic!("expected the original urgent message");
    };
    assert_eq!(msg.take(&BLOB).unwrap(), value);
    assert_eq!(pair.a.session(pair.to_b.peer), Some(session));
}

#[test]
fn heartbeat_survives_delivery_pressure_without_admitting_more_data() {
    let mut pair = Pair::with_config(Mode::Tcp, |a, b| {
        for config in [a, &mut *b] {
            config.heartbeat = Duration::from_millis(30);
            config.session_timeout = Duration::from_millis(450);
        }
        b.limits.recv_buffered = 1024;
    });
    let links = [&pair.a, &pair.b];
    let session = pair.b.session(pair.to_a.peer).unwrap();
    let value = vec![6u8; 16 << 10];
    pair.caller
        .send(pair.to_b, &BLOB, value.clone(), send_opts())
        .unwrap();
    drive_until(&links, "delivery paused", || {
        pair.b.receive_pressure().paused.then_some(())
    });
    let pressure = pair.b.receive_pressure();
    drive_for(&links, Duration::from_millis(700));
    assert_eq!(pair.b.session(pair.to_a.peer), Some(session));
    pair.caller
        .send(pair.to_b, &NOTICE, 42, send_opts())
        .unwrap();
    drive_for(&links, Duration::from_millis(150));
    assert_eq!(pair.server.pending(), 1);
    assert_eq!(pair.b.receive_pressure(), pressure);
    let Incoming::Message(msg) = pair.server.poll().unwrap() else {
        panic!("expected the pressure-causing message");
    };
    assert_eq!(msg.take(&BLOB).unwrap(), value);
    assert_eq!(notice(&links, &mut pair.server), 42);
    assert_eq!(pair.b.session(pair.to_a.peer), Some(session));
}
