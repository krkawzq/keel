#![cfg(feature = "runtime")]

use std::sync::mpsc;
use std::time::{Duration, Instant};

use keel_link::{
    Addr, CallOpts, DialSpec, Endpoint, EndpointOpts, Error, Incoming, Link, LinkConfig, Message,
    Method, Retry, SendOpts, SessionId,
};
use keel_runtime::{Flow, LoopConfig, LoopId, Runtime};

const TIMEOUT: Duration = Duration::from_secs(3);
const BODY: Message<Vec<u8>> = Message::new("body", 1);
const RPC: Method<u32, u32> = Method::new("rpc", 1);

fn wait_session(link: &Link, peer: keel_link::Peer, server: &Link, old: Option<SessionId>) {
    let deadline = Instant::now() + TIMEOUT;
    loop {
        server.poll_wait(Some(Duration::from_millis(1)));
        if link
            .session(peer)
            .is_some_and(|(session, _)| Some(session) != old)
        {
            return;
        }
        assert!(Instant::now() < deadline, "waiting for link session");
    }
}

fn receive(link: &Link, endpoint: &mut Endpoint) -> Incoming {
    let deadline = Instant::now() + TIMEOUT;
    loop {
        if let Some(incoming) = endpoint.poll() {
            return incoming;
        }
        link.poll_wait(Some(Duration::from_millis(1)));
        assert!(Instant::now() < deadline, "waiting for endpoint message");
    }
}

#[test]
fn wakes_for_external_write_interest_and_handles_reconnect_and_timer() {
    let path = std::env::temp_dir().join(format!("keel-rt-{}.sock", std::process::id()));
    let config = LinkConfig {
        name: "server".into(),
        listen: Some(keel_link::LinkAddr::Unix(path)),
        heartbeat: Duration::from_secs(1),
        session_timeout: Duration::from_secs(10),
        ..LinkConfig::default()
    };
    let server = Link::new(config.clone()).unwrap();
    let mut receiver = server.endpoint("sink", EndpointOpts::default()).unwrap();
    let link = Link::new_runtime(LinkConfig {
        name: "client".into(),
        heartbeat: config.heartbeat,
        session_timeout: config.session_timeout,
        ..LinkConfig::default()
    })
    .unwrap();
    let mut sender = link.endpoint("sender", EndpointOpts::default()).unwrap();
    let peer = link
        .dial(DialSpec {
            name: "server".into(),
            addr: server.local_addr().unwrap(),
            retry: Retry::Backoff {
                initial: Duration::from_millis(2),
                max: Duration::from_millis(20),
                attempts: None,
            },
        })
        .unwrap();
    let runtime = Runtime::builder()
        .add_loop(LoopConfig::thread("link"))
        .build()
        .unwrap();
    let (started, running) = mpsc::sync_channel(1);
    let mut started = Some(started);
    let driver = runtime.loop_handle(LoopId(0)).attach(
        link.runtime_source(move |_, ready| {
            ready.unwrap();
            if let Some(started) = started.take() {
                started.send(()).unwrap();
            }
            Flow::Idle
        })
        .unwrap(),
    );
    running.recv_timeout(TIMEOUT).unwrap();
    wait_session(&link, peer, &server, None);
    let first = link.session(peer).unwrap().0;
    let target = Addr {
        peer,
        ep: receiver.id(),
    };

    assert!(link.has_runtime_driver());
    let mut payload = vec![0; 32];
    for round in 0..16 {
        for i in 0..32 {
            payload[..2].copy_from_slice(&[round, i]);
            sender
                .send_notify_ref(
                    target,
                    &BODY,
                    &payload,
                    SendOpts {
                        flush: keel_link::Flush::Defer,
                        ..Default::default()
                    },
                )
                .unwrap();
        }
        for i in 0..32 {
            let Incoming::Message(msg) = receive(&server, &mut receiver) else {
                panic!()
            };
            assert_eq!(msg.take(&BODY).unwrap()[..2], [round, i]);
        }
    }

    // The peer has not polled for this message. A socket buffer cannot hold
    // the payload, so an application thread must publish write interest.
    let bytes = vec![91; 1 << 20];
    sender
        .send(target, &BODY, bytes.clone(), SendOpts::default())
        .unwrap();
    assert!(link.stats().sessions[0].normal_queued > 0);
    let Incoming::Message(message) = receive(&server, &mut receiver) else {
        panic!("expected a message after a partial write");
    };
    assert_eq!(message.take(&BODY).unwrap(), bytes);
    assert_eq!(link.stats().sessions[0].normal_queued, 0);

    server.close();
    let replacement = Link::new(config).unwrap();
    let mut receiver = replacement
        .endpoint("sink", EndpointOpts::default())
        .unwrap();
    wait_session(&link, peer, &replacement, Some(first));
    sender
        .send(target, &BODY, vec![6], SendOpts::default())
        .unwrap();
    let Incoming::Message(message) = receive(&replacement, &mut receiver) else {
        panic!("expected a message on the replacement session");
    };
    assert_eq!(message.take(&BODY).unwrap(), [6]);

    let call = sender
        .call(
            target,
            &RPC,
            1,
            CallOpts {
                deadline: Some(Instant::now() + Duration::from_millis(25)),
                ..CallOpts::default()
            },
        )
        .unwrap();
    let Incoming::Reply {
        call: resolved,
        result,
    } = sender.poll_timeout(Some(TIMEOUT)).unwrap()
    else {
        panic!("expected call timeout");
    };
    assert_eq!(resolved, call);
    assert!(matches!(result, Err(Error::Timeout)));
    assert!(driver.error().is_none());
    link.close();
}

#[test]
fn detaching_after_publishing_a_deferred_frame_makes_progress() {
    let peer = Link::new(LinkConfig {
        name: "sink".into(),
        listen: Some(keel_link::LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
        ..Default::default()
    })
    .unwrap();
    let mut sink = peer.endpoint("receiver", Default::default()).unwrap();
    let link = Link::new_runtime(LinkConfig {
        name: "sender".into(),
        ..Default::default()
    })
    .unwrap();
    let sender = link.endpoint("publisher", Default::default()).unwrap();
    let remote = link
        .dial(DialSpec {
            name: peer.name().into(),
            addr: peer.local_addr().unwrap(),
            retry: Retry::Never,
        })
        .unwrap();
    let deadline = Instant::now() + TIMEOUT;
    while link.session(remote).is_none() {
        link.poll();
        peer.poll();
        assert!(Instant::now() < deadline);
    }
    let dest = Addr {
        peer: remote,
        ep: sink.id(),
    };
    let runtime = Runtime::builder()
        .add_loop(LoopConfig::thread("detach"))
        .build()
        .unwrap();
    let source = runtime.loop_handle(LoopId(0)).attach(
        link.runtime_source(move |_, ready| {
            ready.unwrap();
            sender
                .send_notify_ref(
                    dest,
                    &BODY,
                    &vec![7],
                    SendOpts {
                        flush: keel_link::Flush::Defer,
                        ..Default::default()
                    },
                )
                .unwrap();
            Flow::Done
        })
        .unwrap(),
    );
    // No further poll of the sending Link is available to forward this frame.
    let Incoming::Message(msg) = receive(&peer, &mut sink) else {
        panic!()
    };
    assert_eq!(msg.take(&BODY).unwrap(), [7]);
    assert!(!link.has_runtime_driver());
    assert!(source.error().is_none());
}

#[test]
fn runtime_drains_hung_up_socket_after_low_water_wake() {
    use keel_link::{DownReason, Flush, PeerEvent, Watch};
    const NOTE: Message<u64> = Message::new("note", 1);
    let path = std::env::temp_dir().join(format!("keel-rt-drain-{}.sock", std::process::id()));
    let server = Link::new(LinkConfig {
        name: "source".into(),
        listen: Some(keel_link::LinkAddr::Unix(path)),
        ..Default::default()
    })
    .unwrap();
    let mut config = LinkConfig {
        name: "sink".into(),
        ..Default::default()
    };
    config.limits.recv_buffered = 64;
    let link = Link::new_runtime(config).unwrap();
    let sender = server.endpoint("sender", Default::default()).unwrap();
    let mut receiver = link.endpoint("receiver", Default::default()).unwrap();
    let peer = link
        .dial(DialSpec {
            name: server.name().into(),
            addr: server.local_addr().unwrap(),
            retry: Retry::Never,
        })
        .unwrap();
    let deadline = Instant::now() + TIMEOUT;
    while link.session(peer).is_none() {
        server.poll();
        link.poll();
        assert!(Instant::now() < deadline);
    }
    link.undial(peer);
    receiver.watch(Watch::Peer(peer));
    let destination = Addr {
        peer: server.peer(link.name()),
        ep: receiver.id(),
    };
    for i in 0..128 {
        sender
            .send(
                destination,
                &NOTE,
                i,
                SendOpts {
                    flush: Flush::Defer,
                    ..Default::default()
                },
            )
            .unwrap();
    }
    server.flush();
    server.close_session(destination.peer);
    let runtime = Runtime::builder()
        .add_loop(LoopConfig::thread("drain"))
        .build()
        .unwrap();
    let driver = runtime.loop_handle(LoopId(0)).attach(
        link.runtime_source(|_, ready| {
            ready.unwrap();
            Flow::Idle
        })
        .unwrap(),
    );
    for expected in 0..128 {
        let Some(Incoming::Message(msg)) = receiver.poll_timeout(Some(TIMEOUT)) else {
            panic!(
                "missing message {expected}, driver error {:?}",
                driver.error()
            )
        };
        assert_eq!(msg.take(&NOTE).unwrap(), expected);
    }
    assert!(matches!(
        receiver.poll_timeout(Some(TIMEOUT)),
        Some(Incoming::Peer(PeerEvent::Down {
            reason: DownReason::Closed,
            ..
        }))
    ));
    assert!(driver.error().is_none());
    link.close();
}

#[test]
fn runtime_keeps_idle_peer_alive_while_another_peer_fills_the_mailbox() {
    let config = |name: &str| LinkConfig {
        name: name.into(),
        heartbeat: Duration::from_millis(30),
        session_timeout: Duration::from_millis(450),
        ..Default::default()
    };
    let mut sink_config = config("sink");
    sink_config.limits.recv_buffered = 1024;
    sink_config.listen = Some("tcp:127.0.0.1:0".parse().unwrap());
    let sink = Link::new_runtime(sink_config).unwrap();
    let mut receiver = sink.endpoint("receiver", Default::default()).unwrap();
    let runtime = Runtime::builder()
        .add_loop(LoopConfig::thread("pressure"))
        .build()
        .unwrap();
    let driver = runtime.loop_handle(LoopId(0)).attach(
        sink.runtime_source(|_, ready| {
            ready.unwrap();
            Flow::Idle
        })
        .unwrap(),
    );
    let dial = |name| {
        let link = Link::new(config(name)).unwrap();
        let peer = link
            .dial(DialSpec {
                name: sink.name().into(),
                addr: sink.local_addr().unwrap(),
                retry: Retry::Never,
            })
            .unwrap();
        wait_session(&link, peer, &link, None);
        (link, peer)
    };
    let (sender, to_sink) = dial("data");
    let (other, other_peer) = dial("control");
    let session = other.session(other_peer).unwrap();
    let destination = Addr {
        peer: to_sink,
        ep: receiver.id(),
    };
    let source = sender.endpoint("source", Default::default()).unwrap();
    source
        .send(destination, &BODY, vec![8; 16384], SendOpts::default())
        .unwrap();
    let deadline = Instant::now() + TIMEOUT;
    while !sink.receive_pressure().paused {
        sender.poll_wait(Some(Duration::from_millis(1)));
        assert!(Instant::now() < deadline);
    }
    let until = Instant::now() + Duration::from_millis(800);
    while Instant::now() < until {
        sender.poll();
        other.poll_wait(Some(Duration::from_millis(1)));
    }
    assert_eq!(other.session(other_peer), Some(session));
    assert!(driver.error().is_none());
    let Incoming::Message(msg) = receiver.poll().unwrap() else {
        panic!("expected the queued frame");
    };
    assert_eq!(msg.take(&BODY).unwrap(), vec![8; 16384]);
    sink.close();
}
