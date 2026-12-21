use super::*;
use std::{net::TcpListener, thread};

const SECRET: [u8; 32] = [42; 32];

fn listener() -> TcpListener {
    TcpListener::bind("127.0.0.1:0").unwrap()
}

fn limits() -> Limits {
    Limits {
        max_bytes: CHUNK * 3,
        timeout: Duration::from_secs(3),
    }
}

fn pair() -> (Channel, Channel, TcpListener) {
    let listener = listener();
    let (client, server) = thread::scope(|s| {
        let server = s.spawn(|| {
            let (stream, _) = listener.accept().unwrap();
            let smaller = Limits {
                max_bytes: CHUNK * 2 + 1,
                ..limits()
            };
            Channel::accept(stream, 1, &SECRET, smaller).unwrap()
        });
        let client =
            Channel::connect(listener.local_addr().unwrap(), 1, &SECRET, limits()).unwrap();
        (client, server.join().unwrap())
    });
    (client, server, listener)
}

fn resume(listener: &TcpListener, client: &mut Channel, server: &mut Channel) -> (Resume, Resume) {
    thread::scope(|s| {
        let accepted = s.spawn(|| server.reaccept(listener.accept().unwrap().0).unwrap());
        let connected = client.reconnect(listener.local_addr().unwrap()).unwrap();
        (connected, accepted.join().unwrap())
    })
}

fn transfer(sender: &mut Channel, receiver: &mut Channel, data: &[u8]) {
    thread::scope(|s| {
        let send = s.spawn(|| sender.send(data).unwrap());
        assert_eq!(receiver.recv().unwrap(), data);
        send.join().unwrap();
    });
}

#[test]
fn round_trip_negotiates_a_limit_and_chunks_both_directions() {
    let (mut client, mut server, _) = pair();
    assert_eq!(client.max_bytes(), CHUNK * 2 + 1);
    assert_eq!(server.max_bytes(), client.max_bytes());
    let payload = (0..client.max_bytes()).map(|i| i as u8).collect::<Vec<_>>();
    assert_eq!(
        client.send(&vec![1; payload.len() + 1]).unwrap_err().kind(),
        io::ErrorKind::InvalidInput
    );
    transfer(&mut client, &mut server, &payload);
    transfer(&mut server, &mut client, &payload);
    transfer(&mut client, &mut server, &[]);
}

#[test]
fn both_peers_require_matching_session_and_key() {
    for (session, key) in [(1, [11; 32]), (2, SECRET)] {
        let listener = listener();
        thread::scope(|s| {
            s.spawn(|| {
                let stream = listener.accept().unwrap().0;
                assert!(Channel::accept(stream, session, &key, limits()).is_err());
            });
            assert!(
                Channel::connect(listener.local_addr().unwrap(), 1, &SECRET, limits()).is_err()
            );
        });
    }
}

#[test]
fn invalid_sequence_size_or_digest_fails_before_delivery() {
    for mut meta in [header(2, &[]), header(1, &[]), header(1, b"a")] {
        let (mut client, mut server, _) = pair();
        let mut wire = client.wire.take().unwrap();
        if meta == header(1, &[]) {
            meta[8..16].copy_from_slice(&u64::MAX.to_be_bytes());
        }
        wire.write(Kind::Header, &meta).unwrap();
        if meta == header(1, b"a") {
            wire.write(Kind::Chunk, b"b").unwrap();
        }
        assert_eq!(
            server.recv().unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(server.received, [0; HEADER]);
        assert!(server.wire.is_none());
    }
}

#[test]
fn incomplete_chunk_then_retry_only_accepts_identical_payload() {
    let (mut client, mut server, listener) = pair();
    let payload = vec![9; CHUNK + 1];
    let meta = header(1, &payload);
    client.pending = Some(meta);
    let mut wire = client.wire.take().unwrap();
    thread::scope(|s| {
        s.spawn(move || {
            wire.write(Kind::Header, &meta).unwrap();
            wire.write(Kind::Chunk, &vec![9; CHUNK]).unwrap();
        });
        assert_eq!(
            server.recv().unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
    });
    assert_eq!(
        resume(&listener, &mut client, &mut server),
        (Resume::Resend, Resume::Continue)
    );
    assert_eq!(
        client.send(b"other").unwrap_err().kind(),
        io::ErrorKind::InvalidInput
    );
    transfer(&mut client, &mut server, &payload);
}

#[test]
fn lost_receipt_reconciles_without_redelivery() {
    let (mut client, mut server, listener) = pair();
    let meta = header(1, b"first");
    client.pending = Some(meta);
    let mut wire = client.wire.take().unwrap();
    wire.write(Kind::Header, &meta).unwrap();
    wire.write(Kind::Chunk, b"first").unwrap();
    assert_eq!(server.recv().unwrap(), b"first");
    // Lose the response after the receiver has committed its cursor.
    drop(wire);
    assert!(server.send(b"reply").is_err());
    assert_eq!(
        resume(&listener, &mut client, &mut server),
        (Resume::Delivered, Resume::Resend)
    );
    transfer(&mut server, &mut client, b"reply");
    transfer(&mut client, &mut server, b"second");
}

#[test]
fn stalled_read_is_bounded_and_a_new_channel_cannot_resume_it() {
    let (mut client, mut server, listener) = pair();
    client.limits.timeout = Duration::from_millis(100);
    assert_eq!(client.recv().unwrap_err().kind(), io::ErrorKind::TimedOut);
    assert!(server.recv().is_err());
    thread::scope(|s| {
        s.spawn(|| assert!(server.reaccept(listener.accept().unwrap().0).is_err()));
        assert!(Channel::connect(listener.local_addr().unwrap(), 1, &SECRET, limits()).is_err());
    });
}

#[test]
fn sender_requires_a_receipt_of_the_right_kind_and_digest() {
    for (kind, receipt) in [(Kind::Header, header(1, b"")), (Kind::Ack, header(1, b"x"))] {
        let (mut client, mut server, _) = pair();
        let mut wire = server.wire.take().unwrap();
        thread::scope(|s| {
            s.spawn(move || {
                wire.read(Kind::Header, HEADER).unwrap();
                wire.write(kind, &receipt).unwrap();
            });
            assert_eq!(
                client.send(b"").unwrap_err().kind(),
                io::ErrorKind::InvalidData
            );
        });
        assert_eq!(client.sent, [0; HEADER]);
        assert!(client.wire.is_none());
    }
}

#[test]
fn supervisor_interrupts_receive_without_pinning_the_socket() {
    let (mut client, mut server, listener) = pair();
    let cancel = client.cancellation_handle().unwrap();
    thread::scope(|s| {
        let read = s.spawn(|| client.recv());
        assert!(server.wire.is_some());
        cancel.cancel().unwrap();
        cancel.cancel().unwrap();
        assert_eq!(
            read.join().unwrap().unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
    });
    assert!(server.recv().is_err());
    assert!(client.cancellation_handle().is_err());
    assert_eq!(
        resume(&listener, &mut client, &mut server),
        (Resume::Continue, Resume::Continue)
    );
    cancel.cancel().unwrap();
    transfer(&mut server, &mut client, b"new session");
}

#[test]
fn timeout_change_preserves_phase_budget_across_reconnect() {
    let (mut client, mut server, listener) = pair();
    let instant = Instant::now();
    client.limit_until(instant);
    client.set_message_timeout(Duration::from_secs(60)).unwrap();
    assert!(client.set_message_timeout(Duration::ZERO).is_err());
    assert!(client.set_message_timeout(Duration::MAX).is_err());
    assert_eq!(client.limits.timeout, Duration::from_secs(60));
    assert_eq!(client.recv().unwrap_err().kind(), io::ErrorKind::TimedOut);
    assert!(server.recv().is_err());
    assert_eq!(
        client
            .reconnect(listener.local_addr().unwrap())
            .unwrap_err()
            .kind(),
        io::ErrorKind::TimedOut
    );
    client.limit_until(Instant::now() + limits().timeout);
    assert_eq!(
        resume(&listener, &mut client, &mut server),
        (Resume::Continue, Resume::Continue)
    );
    transfer(&mut client, &mut server, b"new phase");
}

#[test]
fn cancelling_a_pending_receipt_preserves_exactly_one_retry() {
    let (mut client, mut server, listener) = pair();
    let cancel = client.cancellation_handle().unwrap();
    let payload = vec![0x34; CHUNK + 1];
    let expected = header(1, &payload);
    thread::scope(|scope| {
        let sender = scope.spawn(|| client.send(&payload));
        let mut wire = server.wire.take().unwrap();
        assert_eq!(wire.read(Kind::Header, HEADER).unwrap(), expected);
        assert_eq!(wire.read(Kind::Chunk, CHUNK).unwrap(), &payload[..CHUNK]);
        assert_eq!(wire.read(Kind::Chunk, 1).unwrap(), &payload[CHUNK..]);
        // Stop while the receiver still holds an unacknowledged message.
        cancel.cancel().unwrap();
        assert!(sender.join().unwrap().is_err());
    });
    assert_eq!(client.pending, Some(expected));
    assert_eq!(
        resume(&listener, &mut client, &mut server),
        (Resume::Resend, Resume::Continue)
    );
    cancel.cancel().unwrap();
    transfer(&mut client, &mut server, &payload);
    assert_eq!(server.received, expected);
    assert_eq!(client.pending, None);
    transfer(&mut client, &mut server, b"next");
    assert_eq!(server.received, header(2, b"next"));
}
