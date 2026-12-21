mod common;

use std::collections::HashMap;
use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use common::*;
use keel_link::{
    Addr, Endpoint, EpId, Error, Flush, Incoming, Link, Message, Method, PeerEvent, Prio,
    RejectReason, Responder, SendOpts, Spin, StreamKind, Target, WaitSet, Watch,
};

#[test]
fn interactions_and_order() {
    for mode in MODES {
        eprintln!("{mode:?}");
        let Pair {
            a,
            b,
            mut caller,
            mut server,
            to_a,
            to_b,
            ..
        } = Pair::new(mode);
        let links = [&a, &b];
        let mut calls = Vec::new();
        for n in 0..8 {
            caller.send(to_b, &NOTICE, n * 2, send_opts()).unwrap();
            calls.push(caller.call(to_b, &RPC, n * 2 + 1, call_opts(None)).unwrap());
        }
        let mut tx = caller
            .open_stream(to_b, &STREAM, 101, stream_opts(16))
            .unwrap();
        for n in 0..8 {
            tx.send(n + 200).unwrap();
        }
        tx.end().unwrap();

        for (n, call) in (0..8).zip(calls) {
            let Incoming::Message(message) = next(&links, &mut server) else {
                panic!("expected message {n}");
            };
            assert_eq!(message.from(), to_a);
            assert_eq!(message.source_session(), b.session(to_a.peer));
            assert_eq!(message.epoch(), 1);
            assert_eq!(message.take(&NOTICE).unwrap(), n * 2);
            let req = request(&links, &mut server);
            assert_eq!(req.from(), to_a);
            assert_eq!(req.epoch(), 1);
            let (value, response) = req.take(&RPC).unwrap();
            assert_eq!(value, n * 2 + 1);
            response.reply(value + 50).unwrap();
            assert_eq!(
                reply(&links, &mut caller, call)
                    .unwrap()
                    .take(&RPC)
                    .unwrap(),
                n * 2 + 51
            );
        }

        let Incoming::StreamOpen(mut rx) = next(&links, &mut server) else {
            panic!("expected stream open");
        };
        assert_eq!(rx.from(), to_a);
        assert_eq!(rx.take_head(&STREAM).unwrap(), 101);
        for n in 0..8 {
            let Incoming::StreamItem { stream, item } = next(&links, &mut server) else {
                panic!("expected stream item {n}");
            };
            assert_eq!(stream, rx.id());
            assert_eq!(item.take(&STREAM).unwrap(), n + 200);
        }
        assert!(matches!(
            next(&links, &mut server),
            Incoming::StreamEnd { stream, result: Ok(()) } if stream == rx.id()
        ));
        drop(rx);
        assert!(caller.poll().is_none());
        assert!(server.poll().is_none());
    }
}

#[test]
fn deadlines_and_cancel_drop_late_replies() {
    for mode in MODES {
        eprintln!("{mode:?}");
        let Pair {
            a,
            b,
            mut caller,
            mut server,
            to_a,
            to_b,
            ..
        } = Pair::new(mode);
        let links = [&a, &b];
        let deadline = Instant::now() + Duration::from_millis(80);
        let timed_out = caller
            .call(to_b, &RPC, 1, call_opts(Some(deadline)))
            .unwrap();
        let (_, responder) = request(&links, &mut server).take(&RPC).unwrap();
        assert!(matches!(
            reply(&links, &mut caller, timed_out),
            Err(Error::Timeout)
        ));
        assert!(Instant::now() >= deadline);
        if mode.local() {
            assert!(
                matches!(server.poll(), Some(Incoming::Cancel(id)) if id == responder.request())
            );
        }
        responder.reply(11).unwrap();

        let id = caller.call(to_b, &RPC, 2, call_opts(None)).unwrap();
        let req = request(&links, &mut server);
        let request_id = req.id();
        let (_, responder) = req.take(&RPC).unwrap();
        caller.cancel(id);
        assert!(matches!(
            caller.poll(),
            Some(Incoming::Reply { call, result: Err(Error::Cancelled) }) if call == id
        ));
        assert!(
            matches!(next(&links, &mut server), Incoming::Cancel(received) if received == request_id)
        );
        responder.reply(22).unwrap();
        server.send(to_a, &NOTICE, 3, send_opts()).unwrap();
        assert_eq!(notice(&links, &mut caller), 3);
        assert!(caller.poll().is_none());
        assert_eq!(a.stats().late_replies, 2);
    }
}

#[test]
fn responder_drop_reject_and_wrong_method() {
    const OTHER: Method<u64, u64> = Method::new("test.other", 1);
    for mode in MODES {
        eprintln!("{mode:?}");
        let Pair {
            a,
            b,
            mut caller,
            mut server,
            to_b,
            ..
        } = Pair::new(mode);
        let links = [&a, &b];

        let id = caller.call(to_b, &RPC, 0, call_opts(None)).unwrap();
        drop(request(&links, &mut server).take(&RPC).unwrap().1);
        assert!(matches!(
            reply(&links, &mut caller, id),
            Err(Error::Rejected(RejectReason::Dropped))
        ));

        let id = caller.call(to_b, &RPC, 1, call_opts(None)).unwrap();
        request(&links, &mut server).reject(RejectReason::UnknownMethod);
        assert!(matches!(
            reply(&links, &mut caller, id),
            Err(Error::Rejected(RejectReason::UnknownMethod))
        ));

        let id = caller.call(to_b, &RPC, 2, call_opts(None)).unwrap();
        assert!(matches!(
            request(&links, &mut server).take(&OTHER),
            Err(Error::Codec)
        ));
        assert!(matches!(reply(&links, &mut caller, id), Err(Error::Codec)));
        assert!(caller.poll().is_none());
    }
}

#[test]
fn delegates_replies() {
    const DELEGATE: Message<Responder<u64>> = Message::new("test.delegate", 1);
    for mode in MODES {
        eprintln!("{mode:?}");
        let Pair {
            a,
            b,
            mut caller,
            mut server,
            to_b,
            dir,
            ..
        } = Pair::new(mode);
        let c = if mode.local() {
            a.clone()
        } else {
            Link::new(config(mode, "c", &dir)).unwrap()
        };
        let mut delegate = endpoint(&c, "delegate", 0, false);
        let links = [&a, &b, &c];
        let to_c = if mode.local() {
            delegate.addr()
        } else {
            dial(&b, &c, retry());
            drive_until(&links, "service to delegate session", || {
                connected(&b, &c).then_some(())
            });
            remote(&b, c.name(), delegate.name())
        };

        let rounds = if mode.local() { 1 } else { 2 };
        for round in 0..rounds {
            let can_reply = mode.local() || round == 1;
            if !mode.local() && can_reply {
                dial(&a, &c, retry());
                drive_until(&links, "caller to delegate session", || {
                    connected(&a, &c).then_some(())
                });
            }

            let deadline = Instant::now()
                + if can_reply {
                    TIMEOUT
                } else {
                    Duration::from_millis(120)
                };
            let id = caller
                .call(to_b, &RPC, 42, call_opts(Some(deadline)))
                .unwrap();
            let (value, responder) = request(&links, &mut server).take(&RPC).unwrap();
            assert_eq!(value, 42);
            server
                .send(to_c, &DELEGATE, responder, send_opts())
                .unwrap();
            let Incoming::Message(envelope) = next(&links, &mut delegate) else {
                panic!("expected delegated responder");
            };
            let result = envelope.take(&DELEGATE).unwrap().reply(value * 2);
            if can_reply {
                result.unwrap();
                assert_eq!(
                    reply(&links, &mut caller, id).unwrap().take(&RPC).unwrap(),
                    84
                );
            } else {
                assert!(matches!(result, Err(Error::NoRoute)));
                assert!(matches!(
                    reply(&links, &mut caller, id),
                    Err(Error::Timeout)
                ));
            }
            assert!(caller.poll().is_none());
        }
    }
}

#[test]
fn stream_credit_writable_close_and_abort() {
    for mode in MODES {
        eprintln!("{mode:?}");
        let Pair {
            a,
            b,
            mut caller,
            mut server,
            to_b,
            ..
        } = Pair::new(mode);
        let links = [&a, &b];
        let mut tx = caller
            .open_stream(to_b, &STREAM, 1, stream_opts(2))
            .unwrap();
        let Incoming::StreamOpen(rx) = next(&links, &mut server) else {
            panic!("expected stream open");
        };
        assert_eq!(tx.credit(), 2);
        tx.send(10).unwrap();
        tx.send(11).unwrap();
        assert_eq!(tx.credit(), 0);
        assert_eq!(tx.try_send(12).unwrap(), Some(12));
        let Incoming::StreamItem { stream, item } = next(&links, &mut server) else {
            panic!("expected stream item");
        };
        assert_eq!(stream, rx.id());
        assert_eq!(item.take(&STREAM).unwrap(), 10);
        assert!(matches!(next(&links, &mut caller), Incoming::Writable(id) if id == tx.id()));
        assert_eq!(tx.credit(), 1);
        assert_eq!(tx.try_send(12).unwrap(), None);
        drop(rx);
        assert!(matches!(
            next(&links, &mut caller),
            Incoming::StreamEnd { stream, result: Err(Error::Closed) } if stream == tx.id()
        ));
        assert!(matches!(tx.send(13), Err(Error::Closed)));
        assert!(matches!(tx.try_send(13), Err(Error::Closed)));
        drop(tx);

        let tx = caller
            .open_stream(to_b, &STREAM, 2, stream_opts(4))
            .unwrap();
        let Incoming::StreamOpen(mut rx) = next(&links, &mut server) else {
            panic!("expected another stream open");
        };
        assert_eq!(rx.take_head(&STREAM).unwrap(), 2);
        drop(tx);
        assert!(matches!(
            next(&links, &mut server),
            Incoming::StreamEnd { stream, result: Err(Error::Aborted) } if stream == rx.id()
        ));
    }
}

#[test]
fn stream_retry_retains_payload_and_credit_on_wire_backpressure() {
    const DATA: StreamKind<u64, Vec<u8>> = StreamKind::new("test.data", 1);
    for mode in WIRES {
        let mut pair = Pair::with_config(mode, |a, _| a.limits.send_high_water = 2048);
        let links = [&pair.a, &pair.b];
        let mut opts = stream_opts(4);
        opts.flush = Flush::Defer;
        let mut tx = pair.caller.open_stream(pair.to_b, &DATA, 1, opts).unwrap();
        let Incoming::StreamOpen(_rx) = next(&links, &mut pair.server) else {
            panic!()
        };
        assert_eq!(tx.try_send(vec![1; 1400]).unwrap(), None);
        let pending = tx.try_send(vec![2; 1400]).unwrap().unwrap();
        assert_eq!(tx.credit(), 3);
        assert_eq!(pending, vec![2; 1400]);
        let Incoming::StreamItem { item, .. } = next(&links, &mut pair.server) else {
            panic!()
        };
        assert_eq!(item.take(&DATA).unwrap(), vec![1; 1400]);
        assert_eq!(tx.try_send(pending).unwrap(), None);
        let Incoming::StreamItem { item, .. } = next(&links, &mut pair.server) else {
            panic!()
        };
        assert_eq!(item.take(&DATA).unwrap(), vec![2; 1400]);
        assert!(matches!(tx.try_send(vec![0; 2048]), Err(Error::TooLarge)));
    }
}

#[test]
fn missing_routes_sessions_and_endpoints() {
    for mode in MODES {
        eprintln!("{mode:?}");
        let Pair {
            a,
            b,
            mut caller,
            mut server,
            to_b,
            ..
        } = Pair::new(mode);
        let links = [&a, &b];
        let absent = Addr {
            ep: EpId::of("absent"),
            ..to_b
        };
        assert!(matches!(
            caller.send(Target::Service("absent"), &NOTICE, 1, send_opts()),
            Err(Error::NoRoute)
        ));
        let disconnected = remote(&a, "offline", server.name());
        assert!(matches!(
            caller.call(disconnected, &RPC, 2, call_opts(None)),
            Err(Error::NoRoute)
        ));
        assert!(matches!(
            caller.open_stream(disconnected, &STREAM, 3, stream_opts(2)),
            Err(Error::NoRoute)
        ));

        let absent_call = caller.call(absent, &RPC, 4, call_opts(None)).unwrap();
        if mode.local() {
            assert!(matches!(
                caller.poll(),
                Some(Incoming::Reply { call, result: Err(Error::NoEndpoint) }) if call == absent_call
            ));
            assert!(matches!(
                caller.send(absent, &NOTICE, 5, send_opts()),
                Err(Error::NoEndpoint)
            ));
            assert!(matches!(
                caller.open_stream(absent, &STREAM, 6, stream_opts(2)),
                Err(Error::NoEndpoint)
            ));
        } else {
            assert!(matches!(
                reply(&links, &mut caller, absent_call),
                Err(Error::NoEndpoint)
            ));
            let drops = b.stats().no_endpoint;
            caller.send(absent, &NOTICE, 5, send_opts()).unwrap();
            caller.send(to_b, &NOTICE, 55, send_opts()).unwrap();
            assert_eq!(notice(&links, &mut server), 55);
            assert_eq!(b.stats().no_endpoint, drops + 1);
            let tx = caller
                .open_stream(absent, &STREAM, 6, stream_opts(2))
                .unwrap();
            assert!(matches!(
                next(&links, &mut caller),
                Incoming::StreamEnd { stream, result: Err(Error::NoEndpoint) } if stream == tx.id()
            ));
        }
        caller.send(to_b, &NOTICE, 7, send_opts()).unwrap();
        assert_eq!(notice(&links, &mut server), 7);
    }
}

#[test]
fn urgent_frames_overtake_deferred_normal_frames() {
    for mode in WIRES {
        eprintln!("{mode:?}");
        let Pair {
            a,
            b,
            caller,
            mut server,
            to_b,
            ..
        } = Pair::new(mode);
        for n in 0..16 {
            caller
                .send(
                    to_b,
                    &NOTICE,
                    n,
                    SendOpts {
                        prio: Prio::Normal,
                        flush: Flush::Defer,
                    },
                )
                .unwrap();
        }
        b.poll();
        assert!(server.poll().is_none());
        caller
            .send(
                to_b,
                &NOTICE,
                99,
                SendOpts {
                    prio: Prio::Urgent,
                    flush: Flush::Now,
                },
            )
            .unwrap();
        assert_eq!(notice(&[&a, &b], &mut server), 99);
        for n in 0..16 {
            assert_eq!(notice(&[&a, &b], &mut server), n);
        }
    }
}

#[test]
fn replies_overtake_and_bypass_the_normal_queue_limit() {
    for mode in WIRES {
        eprintln!("{mode:?}");
        let mut pair = Pair::with_config(mode, |_, b| b.limits.send_high_water = 256);
        let links = [&pair.a, &pair.b];
        for rejected in [false, true] {
            let id = pair
                .caller
                .call(pair.to_b, &RPC, 1, call_opts(None))
                .unwrap();
            let (_, responder) = request(&links, &mut pair.server).take(&RPC).unwrap();
            let mut queued = 0;
            for n in 0..32 {
                match pair.server.send(
                    pair.to_a,
                    &BLOB,
                    vec![n; 96],
                    SendOpts {
                        prio: Prio::Normal,
                        flush: Flush::Defer,
                    },
                ) {
                    Ok(()) => queued += 1,
                    Err(Error::Full) => break,
                    Err(error) => panic!("unexpected backlog send error: {error:?}"),
                }
            }
            assert!((1..32).contains(&queued));
            if rejected {
                responder.reject(RejectReason::Busy).unwrap();
                assert!(matches!(
                    reply(&links, &mut pair.caller, id),
                    Err(Error::Rejected(RejectReason::Busy))
                ));
            } else {
                responder.reply(2).unwrap();
                assert_eq!(
                    reply(&links, &mut pair.caller, id)
                        .unwrap()
                        .take(&RPC)
                        .unwrap(),
                    2
                );
            }
            for n in 0..queued {
                let Incoming::Message(message) = next(&links, &mut pair.caller) else {
                    panic!("expected deferred normal message");
                };
                assert_eq!(message.take(&BLOB).unwrap(), vec![n; 96]);
            }
        }
    }
}

#[test]
fn wire_body_and_queue_limits() {
    const LARGE_RPC: Method<Vec<u8>, ()> = Method::new("test.large.rpc", 1);
    const LARGE_STREAM: StreamKind<Vec<u8>, ()> = StreamKind::new("test.large.stream", 1);
    for mode in [Mode::Encoded, Mode::Unix, Mode::Tcp] {
        eprintln!("{mode:?}");
        let Pair {
            a,
            b,
            caller,
            mut server,
            to_b,
            ..
        } = Pair::with_config(mode, |a, b| {
            a.limits.max_body = 1024;
            b.limits.max_body = 1024;
            a.limits.send_high_water = 256;
        });
        assert!(matches!(
            caller.send(to_b, &BLOB, vec![0; 1025], send_opts()),
            Err(Error::TooLarge)
        ));
        if mode.local() {
            continue;
        }
        let mut queued = 0;
        for n in 0..32 {
            match caller.send(
                to_b,
                &BLOB,
                vec![n; 96],
                SendOpts {
                    prio: Prio::Normal,
                    flush: Flush::Defer,
                },
            ) {
                Ok(()) => queued += 1,
                Err(Error::Full) => break,
                Err(error) => panic!("unexpected send error: {error:?}"),
            }
        }
        assert!((1..32).contains(&queued));
        assert!(matches!(
            caller.call(to_b, &LARGE_RPC, vec![0; 96], call_opts(None)),
            Err(Error::Full)
        ));
        assert!(matches!(
            caller.open_stream(to_b, &LARGE_STREAM, vec![0; 96], stream_opts(2)),
            Err(Error::Full)
        ));
        a.flush();
        for n in 0..queued {
            let Incoming::Message(value) = next(&[&a, &b], &mut server) else {
                panic!("expected deferred blob {n}");
            };
            assert_eq!(value.take(&BLOB).unwrap(), vec![n; 96]);
        }
        caller.send(to_b, &NOTICE, 7, send_opts()).unwrap();
        assert_eq!(notice(&[&a, &b], &mut server), 7);
    }
}

#[test]
fn routes_keep_in_flight_calls_and_fences_apply_to_source_epoch() {
    for mode in MODES {
        eprintln!("{mode:?}");
        let Pair {
            a,
            b,
            mut caller,
            mut server,
            to_b,
            ..
        } = Pair::new(mode);
        let mut replacement = endpoint(&b, "replacement", 2, false);
        let to_replacement = Addr {
            ep: replacement.id(),
            ..to_b
        };
        let target = || Target::Service("service");
        let links = [&a, &b];
        a.set_route("service", to_b);
        let id = caller.call(target(), &RPC, 1, call_opts(None)).unwrap();
        let mut stream = caller
            .open_stream(target(), &STREAM, 51, stream_opts(4))
            .unwrap();
        a.set_route("service", to_replacement);
        assert_eq!(a.route("service"), Some(to_replacement));
        caller.send(target(), &NOTICE, 2, send_opts()).unwrap();
        stream.send(52).unwrap();
        stream.end().unwrap();
        assert_eq!(notice(&links, &mut replacement), 2);
        let (value, response) = request(&links, &mut server).take(&RPC).unwrap();
        response.reply(value).unwrap();
        assert_eq!(
            reply(&links, &mut caller, id).unwrap().take(&RPC).unwrap(),
            1
        );
        let Incoming::StreamOpen(mut rx) = next(&links, &mut server) else {
            panic!("expected stream at original route");
        };
        assert_eq!(rx.take_head(&STREAM).unwrap(), 51);
        let Incoming::StreamItem { stream, item } = next(&links, &mut server) else {
            panic!("expected stream item at original route");
        };
        assert_eq!(stream, rx.id());
        assert_eq!(item.take(&STREAM).unwrap(), 52);
        assert!(matches!(
            next(&links, &mut server),
            Incoming::StreamEnd { stream, result: Ok(()) } if stream == rx.id()
        ));

        b.fence(caller.id(), 2);
        b.fence(caller.id(), 1);
        caller.send(target(), &NOTICE, 3, send_opts()).unwrap();
        let id = caller.call(target(), &RPC, 4, call_opts(None)).unwrap();
        assert!(matches!(reply(&links, &mut caller, id), Err(Error::Fenced)));
        let tx = caller
            .open_stream(target(), &STREAM, 5, stream_opts(2))
            .unwrap();
        assert!(matches!(
            next(&links, &mut caller),
            Incoming::StreamEnd { stream, result: Err(Error::Fenced) } if stream == tx.id()
        ));
        assert!(replacement.poll().is_none());
        drop(caller);
        let caller = endpoint(&a, "caller", 2, false);
        caller.send(target(), &NOTICE, 6, send_opts()).unwrap();
        assert_eq!(notice(&links, &mut replacement), 6);

        a.remove_route("service");
        assert_eq!(a.route("service"), None);
        assert!(matches!(
            caller.send(target(), &NOTICE, 7, send_opts()),
            Err(Error::NoRoute)
        ));
    }
}

#[test]
fn announces_existing_and_new_services() {
    for mode in WIRES {
        eprintln!("{mode:?}");
        let dir = SocketDir::new();
        let a = Link::new(config(mode, "a", &dir)).unwrap();
        let b = Link::new(config(mode, "b", &dir)).unwrap();
        let mut caller = endpoint(&a, "caller", 0, false);
        let peer = a.peer("b");
        caller.watch(Watch::Peer(peer));
        let _existing = endpoint(&b, "existing", 3, true);
        let _private = endpoint(&b, "private", 4, false);
        dial(&a, &b, retry());
        let links = [&a, &b];
        let Incoming::Peer(PeerEvent::Up {
            peer: up_peer,
            session,
            incarnation,
            services,
        }) = next(&links, &mut caller)
        else {
            panic!("expected Up with existing service");
        };
        assert_eq!(up_peer, peer);
        assert_eq!(incarnation, b.incarnation());
        assert_eq!(services, vec![("existing".to_owned(), 3)]);
        let _new = endpoint(&b, "new", 9, true);
        assert!(matches!(
            next(&links, &mut caller),
            Incoming::Peer(PeerEvent::Announce { peer: p, session: s, name, epoch: 9 })
                if p == peer && s == session && name == "new"
        ));
    }
}

fn wait_in_thread(link: &Link, endpoint: &mut Endpoint) -> Incoming {
    let mut wait = WaitSet::new().unwrap();
    wait.add(link.wait_fd()).unwrap();
    wait.add(endpoint.wait_fd()).unwrap();
    let deadline = Instant::now() + TIMEOUT;
    loop {
        link.poll();
        if let Some(event) = endpoint.poll() {
            return event;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        assert!(
            !remaining.is_zero(),
            "thread waiting at {}",
            endpoint.name()
        );
        wait.wait(Some(remaining)).unwrap();
    }
}

#[test]
fn wait_set_drives_cross_thread_delivery() {
    for mode in MODES {
        eprintln!("{mode:?}");
        let Pair {
            a,
            b,
            mut caller,
            mut server,
            to_b,
            ..
        } = Pair::new(mode);
        std::thread::scope(|scope| {
            let (ready, armed) = std::sync::mpsc::sync_channel(0);
            let worker = scope.spawn(move || {
                let mut wait = WaitSet::new().unwrap();
                wait.add(b.wait_fd()).unwrap();
                wait.add(server.wait_fd()).unwrap();
                assert!(server.poll().is_none());
                ready.send(()).unwrap();
                assert!(wait.wait(Some(TIMEOUT)).unwrap() > 0);
                let Incoming::Request(req) = wait_in_thread(&b, &mut server) else {
                    panic!("expected cross-thread request");
                };
                let (value, response) = req.take(&RPC).unwrap();
                response.reply(value + 1).unwrap();
            });
            armed.recv_timeout(TIMEOUT).unwrap();
            let id = caller.call(to_b, &RPC, 70, call_opts(None)).unwrap();
            let Incoming::Reply { call, result } = wait_in_thread(&a, &mut caller) else {
                panic!("expected cross-thread reply");
            };
            assert_eq!(call, id);
            assert_eq!(result.unwrap().take(&RPC).unwrap(), 71);
            worker.join().unwrap();
        });
    }
}

#[track_caller]
fn poll_inline_events(
    link: &Link,
    endpoint: &mut Endpoint,
    expected: usize,
    mut consume: impl FnMut(&Endpoint, Incoming),
) {
    let deadline = Instant::now() + TIMEOUT;
    let mut received = 0;
    while received < expected {
        let remaining = deadline.saturating_duration_since(Instant::now());
        assert!(!remaining.is_zero(), "timed out at {}", endpoint.name());
        link.poll_wait(Some(remaining));
        while let Some(event) = endpoint.poll() {
            consume(endpoint, event);
            received += 1;
        }
    }
    assert_eq!(received, expected);
}

#[test]
fn poll_wait_drives_inline_rpc_notifications_and_streams() {
    for mode in WIRES {
        eprintln!("{mode:?}");
        let dir = SocketDir::new();
        let a = Link::new(config(mode, "inline-a", &dir)).unwrap();
        let b = Link::new(config(mode, "inline-b", &dir)).unwrap();
        let mut caller = inline_endpoint(&a, "caller", 0);
        let mut server = inline_endpoint(&b, "server", 0);
        let to_b = remote(&a, b.name(), server.name());
        let to_a = remote(&b, a.name(), caller.name());

        dial(&a, &b, retry());
        drive_until(&[&a, &b], "inline session", || {
            connected(&a, &b).then_some(())
        });
        caller.send(to_b, &NOTICE, 7, send_opts()).unwrap();
        let id = caller.call(to_b, &RPC, 9, call_opts(None)).unwrap();
        let mut tx = caller
            .open_stream(to_b, &STREAM, 11, stream_opts(4))
            .unwrap();
        tx.send(12).unwrap();
        tx.send(13).unwrap();
        tx.end().unwrap();

        let mut rx = None;
        let mut items = Vec::new();
        poll_inline_events(&b, &mut server, 6, |server, event| match event {
            Incoming::Message(message) => {
                assert_eq!(message.from(), to_a);
                assert_eq!(message.take(&NOTICE).unwrap(), 7);
                server.send(to_a, &NOTICE, 8, send_opts()).unwrap();
            }
            Incoming::Request(req) => {
                assert_eq!(req.from(), to_a);
                let (value, responder) = req.take(&RPC).unwrap();
                assert_eq!(value, 9);
                responder.reply(10).unwrap();
            }
            Incoming::StreamOpen(mut stream) => {
                assert_eq!(stream.from(), to_a);
                assert_eq!(stream.take_head(&STREAM).unwrap(), 11);
                assert!(rx.replace(stream).is_none());
            }
            Incoming::StreamItem { stream, item } => {
                assert_eq!(stream, rx.as_ref().unwrap().id());
                items.push(item.take(&STREAM).unwrap());
            }
            Incoming::StreamEnd { stream, result } => {
                assert_eq!(stream, rx.take().unwrap().id());
                assert_eq!(items, [12, 13]);
                result.unwrap();
            }
            other => panic!("unexpected inline server event: {other:?}"),
        });
        assert!(rx.is_none());

        let (mut replied, mut notified) = (false, false);
        poll_inline_events(&a, &mut caller, 2, |_, event| match event {
            Incoming::Reply { call, result } => {
                assert_eq!(call, id);
                assert_eq!(result.unwrap().take(&RPC).unwrap(), 10);
                assert!(!std::mem::replace(&mut replied, true));
            }
            Incoming::Message(message) => {
                assert_eq!(message.from(), to_b);
                assert_eq!(message.take(&NOTICE).unwrap(), 8);
                assert!(!std::mem::replace(&mut notified, true));
            }
            other => panic!("unexpected inline caller event: {other:?}"),
        });
        assert!(replied && notified);
    }
}

#[test]
fn cross_thread_local_delivery_wakes_blocked_poll_wait() {
    for mode in [Mode::Local, Mode::Encoded] {
        eprintln!("{mode:?}");
        let dir = SocketDir::new();
        let link = Link::new(config(mode, "inline-local", &dir)).unwrap();
        let sender = endpoint(&link, "sender", 0, false);
        let receiver = inline_endpoint(&link, "receiver", 0);
        let to = receiver.addr();
        send_during_poll_wait(&link, &sender, receiver, to, 2 * TIMEOUT);
    }
}

fn send_during_poll_wait(
    link: &Link,
    sender: &Endpoint,
    mut receiver: Endpoint,
    to: Addr,
    timeout: Duration,
) {
    std::thread::scope(|scope| {
        let (armed_send, armed_recv) = std::sync::mpsc::channel();
        let (wake_send, wake_recv) = std::sync::mpsc::channel();
        let driver = scope.spawn(move || {
            link.poll();
            assert!(receiver.poll().is_none());
            armed_send.send(()).unwrap();
            link.poll_wait(Some(timeout));
            let value = receiver.poll().map(|event| {
                let Incoming::Message(message) = event else {
                    panic!("unexpected inline wake event: {event:?}");
                };
                message.take(&NOTICE).unwrap()
            });
            wake_send.send(value).unwrap();
        });
        armed_recv.recv_timeout(TIMEOUT).unwrap();
        assert!(matches!(
            wake_recv.recv_timeout(Duration::from_millis(30)),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout)
        ));
        sender.send(to, &NOTICE, 42, send_opts()).unwrap();
        assert_eq!(wake_recv.recv_timeout(TIMEOUT).unwrap(), Some(42));
        driver.join().unwrap();
    });
}

#[test]
fn poll_wait_spins_for_delivery_within_timeout_budget() {
    for mode in MODES {
        eprintln!("{mode:?}");
        let dir = SocketDir::new();
        let mut receiving_config = config(mode, "spinning", &dir);
        receiving_config.spin = Spin::Fixed(Duration::from_secs(1));
        receiving_config.heartbeat = TIMEOUT;
        receiving_config.session_timeout = 2 * TIMEOUT;
        let receiving = Link::new(receiving_config).unwrap();
        let sending = if mode.local() {
            receiving.clone()
        } else {
            let mut sending_config = config(mode, "sending", &dir);
            sending_config.heartbeat = TIMEOUT;
            sending_config.session_timeout = 2 * TIMEOUT;
            let sending = Link::new(sending_config).unwrap();
            dial(&sending, &receiving, retry());
            drive_until(&[&sending, &receiving], "spinning receiver session", || {
                connected(&sending, &receiving).then_some(())
            });
            sending
        };
        let sender = endpoint(&sending, "sender", 0, false);
        let receiver = inline_endpoint(&receiving, "receiver", 0);
        let to = if mode.local() {
            receiver.addr()
        } else {
            remote(&sending, receiving.name(), receiver.name())
        };
        // Readiness must be handled in the spin phase because the entire wait fits in its budget.
        send_during_poll_wait(
            &receiving,
            &sender,
            receiver,
            to,
            Duration::from_millis(750),
        );
    }

    let idle = Link::new(keel_link::LinkConfig {
        name: "spinning-idle".into(),
        spin: Spin::Fixed(Duration::from_millis(400)),
        ..keel_link::LinkConfig::default()
    })
    .unwrap();
    assert_eq!(idle.poll(), 0);
    // Exercise both a wait that fits entirely in the spin and one that has a blocking phase.
    for budget in [Duration::from_millis(40), Duration::from_millis(500)] {
        let before = Instant::now();
        assert_eq!(idle.poll_wait(Some(budget)), 0);
        let elapsed = before.elapsed();
        assert!(
            elapsed >= budget && elapsed < budget + Duration::from_millis(200),
            "idle poll_wait budget {budget:?}, elapsed {elapsed:?}",
        );
    }
}

#[track_caller]
fn mailbox_event(endpoint: &mut Endpoint, deadline: Instant) -> Incoming {
    let remaining = deadline.saturating_duration_since(Instant::now());
    assert!(!remaining.is_zero(), "timed out at {}", endpoint.name());
    endpoint
        .poll_timeout(Some(remaining))
        .unwrap_or_else(|| panic!("timed out at {}", endpoint.name()))
}

#[test]
fn concurrent_senders_keep_order_and_complete_each_call_once() {
    const CLIENTS: usize = 4;
    const ROUNDS: usize = 128;
    const EVENTS_PER_CLIENT: usize = 2 * ROUNDS + 1;

    for mode in WIRES {
        eprintln!("{mode:?}");
        let Pair {
            a,
            b,
            mut server,
            to_b,
            dir: _dir,
            ..
        } = Pair::new(mode);
        let clients: Vec<_> = (0..CLIENTS)
            .map(|id| endpoint(&a, &format!("client-{id}"), 0, false))
            .collect();
        let client_indexes: HashMap<_, _> = clients
            .iter()
            .enumerate()
            .map(|(id, client)| (remote(&b, a.name(), client.name()), id))
            .collect();
        let start = Barrier::new(CLIENTS);
        let stop = AtomicBool::new(false);
        let deadline = Instant::now() + TIMEOUT;

        std::thread::scope(|scope| {
            let driver = scope.spawn(|| {
                let mut wait = WaitSet::new().unwrap();
                wait.add(a.wait_fd()).unwrap();
                wait.add(b.wait_fd()).unwrap();
                while !stop.load(Ordering::Relaxed) && Instant::now() < deadline {
                    if a.poll() + b.poll() == 0 {
                        wait.wait(Some(Duration::from_millis(2))).unwrap();
                    }
                }
            });
            let service = scope.spawn(move || {
                let mut received = [0; CLIENTS];
                for _ in 0..CLIENTS * EVENTS_PER_CLIENT {
                    let (from, value, responder) = match mailbox_event(&mut server, deadline) {
                        Incoming::Message(message) => {
                            (message.from(), message.take(&NOTICE).unwrap(), None)
                        }
                        Incoming::Request(req) => {
                            let from = req.from();
                            let (value, responder) = req.take(&RPC).unwrap();
                            (from, value, Some(responder))
                        }
                        other => panic!("unexpected server event: {other:?}"),
                    };
                    let index = client_indexes[&from];
                    let position = &mut received[index];
                    assert!(
                        *position < EVENTS_PER_CLIENT,
                        "duplicate event from {from:?}"
                    );
                    assert_eq!(value, (index * EVENTS_PER_CLIENT + *position) as u64);
                    assert_eq!(responder.is_some(), *position % 2 == 1);
                    *position += 1;
                    if let Some(responder) = responder {
                        responder.reply(value).unwrap();
                    } else if *position == EVENTS_PER_CLIENT {
                        // The final notice follows this server's replies on the same connection.
                        server.send(from, &NOTICE, value, send_opts()).unwrap();
                    }
                }
                assert_eq!(received, [EVENTS_PER_CLIENT; CLIENTS]);
                assert!(server.poll().is_none());
            });

            let workers: Vec<_> = clients
                .into_iter()
                .enumerate()
                .map(|(index, mut client)| {
                    let start = &start;
                    scope.spawn(move || {
                        start.wait();
                        let mut expected = HashMap::with_capacity(ROUNDS);
                        let base = (index * EVENTS_PER_CLIENT) as u64;
                        for round in 0..ROUNDS as u64 {
                            let value = base + 2 * round;
                            client.send(to_b, &NOTICE, value, send_opts()).unwrap();
                            let id = client
                                .call(to_b, &RPC, value + 1, call_opts(Some(deadline)))
                                .unwrap();
                            assert!(expected.insert(id, value + 1).is_none());
                        }
                        let marker = base + 2 * ROUNDS as u64;
                        client.send(to_b, &NOTICE, marker, send_opts()).unwrap();
                        loop {
                            match mailbox_event(&mut client, deadline) {
                                Incoming::Reply { call, result } => {
                                    let value = expected.remove(&call).unwrap_or_else(|| {
                                        panic!(
                                            "unexpected or duplicate reply {call:?} at {}",
                                            client.name()
                                        )
                                    });
                                    assert_eq!(result.unwrap().take(&RPC).unwrap(), value);
                                }
                                Incoming::Message(message) => {
                                    assert_eq!(message.take(&NOTICE).unwrap(), marker);
                                    assert!(expected.is_empty(), "missing replies: {expected:?}");
                                    break;
                                }
                                other => panic!("unexpected client event: {other:?}"),
                            }
                        }
                        assert!(client.poll().is_none());
                    })
                })
                .collect();
            for worker in workers {
                worker.join().unwrap();
            }
            service.join().unwrap();
            stop.store(true, Ordering::Relaxed);
            driver.join().unwrap();
        });
    }
}

#[test]
fn stats_record_method_latency_and_session_activity() {
    for mode in MODES {
        eprintln!("{mode:?}");
        let mut pair = Pair::with_config(mode, |a, b| a.heartbeat = 3 * b.heartbeat);
        let links = [&pair.a, &pair.b];
        if !mode.local() {
            drive_until(&links, "heartbeat RTT sample", || {
                pair.b.stats().sessions.first()?.min_rtt
            });
        }

        for n in 0..4 {
            pair.caller
                .send(pair.to_b, &NOTICE, n, send_opts())
                .unwrap();
            assert_eq!(notice(&links, &mut pair.server), n);
            let call = pair
                .caller
                .call(pair.to_b, &RPC, n, call_opts(None))
                .unwrap();
            let (value, responder) = request(&links, &mut pair.server).take(&RPC).unwrap();
            responder.reply(value).unwrap();
            assert_eq!(
                reply(&links, &mut pair.caller, call)
                    .unwrap()
                    .take(&RPC)
                    .unwrap(),
                n
            );
        }

        let a_stats = pair.a.stats();
        let b_stats = pair.b.stats();
        assert_eq!(a_stats.methods[&NOTICE.id()].sent, 4);
        assert_eq!(b_stats.methods[&NOTICE.id()].received, 4);
        let one_way = &b_stats.methods[&NOTICE.id()].one_way;
        let round_trip = &a_stats.methods[&RPC.id()].round_trip;
        for histogram in [one_way, round_trip] {
            assert_eq!(histogram.count(), 4);
            let median = histogram.quantile(0.5).unwrap();
            let tail = histogram.quantile(0.99).unwrap();
            assert!(median <= tail && tail < TIMEOUT);
        }
        assert_eq!(b_stats.recv_buffered, 0);
        if !mode.local() {
            let [session] = &b_stats.sessions[..] else {
                panic!("expected one session");
            };
            assert_eq!(session.name, pair.a.name());
            assert_eq!(session.incarnation, pair.a.incarnation());
            assert!(session.min_rtt.unwrap() <= session.last_rtt.unwrap());
            assert!(session.clock_offset_ns.is_some());
            assert!(session.sent_frames >= 4 && session.recv_frames >= 8);
            assert!(session.sent_bytes >= session.sent_frames * 56);
            assert!(session.recv_bytes >= session.recv_frames * 56);
            assert!(session.writev_calls > 0);
            assert_eq!(b_stats.sessions_up, 1);
        }
    }
}

#[test]
fn delegated_responder_respects_peer_capacity() {
    const DELEGATE: Message<Responder<u64>> = Message::new("test.delegate", 1);
    for mode in WIRES {
        let mut pair = Pair::new(mode);
        let c = Link::new(config(mode, "c", &pair.dir).with_max_peers(1)).unwrap();
        let mut delegate = endpoint(&c, "delegate", 0, false);
        let links = [&pair.a, &pair.b, &c];
        dial(&pair.b, &c, retry());
        drive_until(&links, "delegate session", || {
            connected(&pair.b, &c).then_some(())
        });
        let id = pair
            .caller
            .call(pair.to_b, &RPC, 42, call_opts(None))
            .unwrap();
        let (_, responder) = request(&links, &mut pair.server).take(&RPC).unwrap();
        pair.server
            .send(
                remote(&pair.b, c.name(), delegate.name()),
                &DELEGATE,
                responder,
                send_opts(),
            )
            .unwrap();
        let Incoming::Message(envelope) = next(&links, &mut delegate) else {
            panic!()
        };
        assert!(matches!(envelope.take(&DELEGATE), Err(Error::Codec)));
        assert_eq!(c.peer_count(), 1);
        assert!(connected(&pair.b, &c));
        pair.caller.cancel(id);
    }
}

#[test]
fn deferred_backlog_does_not_swallow_reply_or_credit() {
    for mode in WIRES {
        let mut pair = Pair::with_config(mode, |_, b| b.limits.urgent_limit = 64);
        let links = [&pair.a, &pair.b];
        let opts = SendOpts {
            prio: Prio::Urgent,
            flush: Flush::Defer,
        };
        let id = pair
            .caller
            .call(pair.to_b, &RPC, 1, call_opts(None))
            .unwrap();
        let (_, responder) = request(&links, &mut pair.server).take(&RPC).unwrap();
        pair.server.send(pair.to_a, &NOTICE, 2, opts).unwrap();
        assert!(matches!(
            pair.server.send(pair.to_a, &NOTICE, 3, opts),
            Err(Error::Full)
        ));
        responder.reply(4).unwrap();
        assert_eq!(notice(&links, &mut pair.caller), 2);
        assert_eq!(
            reply(&links, &mut pair.caller, id)
                .unwrap()
                .take(&RPC)
                .unwrap(),
            4
        );

        let mut tx = pair
            .caller
            .open_stream(pair.to_b, &STREAM, 1, stream_opts(1))
            .unwrap();
        let Incoming::StreamOpen(_rx) = next(&links, &mut pair.server) else {
            panic!()
        };
        tx.send(5).unwrap();
        assert!(matches!(tx.send(6), Err(Error::Full)));
        drive_until(&links, "pending item", || {
            (pair.server.pending() != 0).then_some(())
        });
        pair.server.send(pair.to_a, &NOTICE, 7, opts).unwrap();
        assert!(matches!(
            pair.server.poll(),
            Some(Incoming::StreamItem { .. })
        ));
        assert_eq!(notice(&links, &mut pair.caller), 7);
        assert!(matches!(next(&links, &mut pair.caller), Incoming::Writable(id) if id == tx.id()));
        tx.send(6).unwrap();
    }
}

#[test]
fn blocked_reply_finishes_call_even_without_deadline() {
    let mut pair = Pair::with_config(Mode::Unix, |_, b| b.limits.urgent_limit = 64);
    let links = [&pair.a, &pair.b];
    let id = pair
        .caller
        .call(pair.to_b, &RPC, 1, call_opts(None))
        .unwrap();
    let (_, responder) = request(&links, &mut pair.server).take(&RPC).unwrap();
    pair.server
        .send(
            pair.to_a,
            &BLOB,
            vec![0; 2 << 20],
            SendOpts {
                prio: Prio::Urgent,
                flush: Flush::Now,
            },
        )
        .unwrap();
    assert!(pair.b.stats().sessions[0].urgent_queued > 64);
    assert!(matches!(responder.reply(4), Err(Error::Full)));
    drive_until(&links, "completion after blocked reply", || {
        match pair.caller.poll()? {
            Incoming::Message(_) => None,
            Incoming::Reply {
                call,
                result: Err(Error::PeerLost),
            } if call == id => Some(()),
            other => panic!("unexpected event: {other:?}"),
        }
    });
    assert!(pair.caller.poll().is_none());
}

#[test]
fn cancel_at_normal_high_water_keeps_order_and_frees_the_only_call_slot() {
    for mode in WIRES {
        let Pair {
            a,
            b,
            mut caller,
            mut server,
            to_b,
            ..
        } = Pair::with_config(mode, |a, _| {
            a.limits.send_high_water = 64;
            a.limits.max_calls = 1;
        });
        let links = [&a, &b];
        let mut opts = call_opts(None);
        opts.flush = Flush::Defer;
        let cancelled = caller.call(to_b, &RPC, 1, opts).unwrap();
        assert!(matches!(
            caller.send(to_b, &NOTICE, 2, send_opts()),
            Err(Error::Full)
        ));
        caller.cancel(cancelled);
        caller.cancel(cancelled);
        assert!(matches!(
            reply(&links, &mut caller, cancelled),
            Err(Error::Cancelled)
        ));

        let (_, stale) = request(&links, &mut server).take(&RPC).unwrap();
        assert!(matches!(next(&links, &mut server), Incoming::Cancel(id) if id == stale.request()));
        let live = caller.call(to_b, &RPC, 3, call_opts(None)).unwrap();
        stale.reply(99).unwrap();
        let (value, response) = request(&links, &mut server).take(&RPC).unwrap();
        assert_eq!(value, 3);
        response.reply(4).unwrap();
        assert_eq!(
            reply(&links, &mut caller, live)
                .unwrap()
                .take(&RPC)
                .unwrap(),
            4
        );
        assert_eq!(a.stats().late_replies, 1);
        assert!(caller.poll().is_none());
        assert!(server.poll().is_none());
    }
}

#[test]
fn dropping_a_caller_only_cancels_its_unfinished_local_work() {
    for mode in MODES {
        let Pair {
            a,
            b,
            mut caller,
            mut server,
            to_b,
            ..
        } = Pair::new(mode);
        let links = [&a, &b];
        let done = caller.call(to_b, &RPC, 1, call_opts(None)).unwrap();
        request(&links, &mut server)
            .take(&RPC)
            .unwrap()
            .1
            .reply(1)
            .unwrap();
        reply(&links, &mut caller, done).unwrap();

        caller.call(to_b, &RPC, 2, call_opts(None)).unwrap();
        let (_, pending) = request(&links, &mut server).take(&RPC).unwrap();
        drop(caller);
        let mut replacement = endpoint(&a, "caller", 2, false);
        if mode.local() {
            assert!(matches!(server.poll(), Some(Incoming::Cancel(id)) if id == pending.request()));
        }
        pending.reply(2).unwrap();
        let fresh = replacement.call(to_b, &RPC, 3, call_opts(None)).unwrap();
        let (value, response) = request(&links, &mut server).take(&RPC).unwrap();
        assert_eq!(value, 3);
        response.reply(4).unwrap();
        assert_eq!(
            reply(&links, &mut replacement, fresh)
                .unwrap()
                .take(&RPC)
                .unwrap(),
            4
        );
        assert!(server.poll().is_none());
        assert!(replacement.poll().is_none());
    }
}

#[test]
fn stalled_local_mailbox_bounds_cancel_churn_and_reserves_urgent_calls() {
    for mode in [Mode::Local, Mode::Encoded] {
        let mut pair = Pair::with_config(mode, |a, _| a.limits.max_calls = 1);
        let mut other = endpoint(&pair.a, "other", 1, false);
        for (prio, capacity) in [(Prio::Normal, 1024), (Prio::Urgent, 64)] {
            let mut opts = call_opts(None);
            opts.prio = prio;
            for n in 0..capacity {
                let id = pair.caller.call(pair.to_b, &RPC, n, opts).unwrap();
                pair.caller.cancel(id);
                assert!(matches!(pair.caller.poll(), Some(Incoming::Reply {
                    call, result: Err(Error::Cancelled)
                }) if call == id));
            }
            // A different origin cannot bypass the destination budget.
            for _ in 0..256 {
                assert!(matches!(
                    other.call(pair.to_b, &RPC, 42, opts),
                    Err(Error::Full)
                ));
            }
            assert!(other.poll().is_none());
        }
        let queued = 1024 + 64;
        assert_eq!(pair.server.pending(), queued * 2);
        // One-way control and replies still progress when both budgets are full.
        other.send(pair.to_b, &NOTICE, 7, send_opts()).unwrap();
        let reverse = pair
            .server
            .call(other.addr(), &RPC, 9, call_opts(None))
            .unwrap();
        request(&[], &mut other)
            .take(&RPC)
            .unwrap()
            .1
            .reply(10)
            .unwrap();

        let stale = request(&[], &mut pair.server);
        assert!(stale.is_expired());
        let live = other.call(pair.to_b, &RPC, 11, call_opts(None)).unwrap();
        assert!(matches!(pair.server.poll(), Some(Incoming::Cancel(id)) if id == stale.id()));
        drop(stale);
        for _ in 1..queued {
            let req = request(&[], &mut pair.server);
            assert!(req.is_expired());
            assert!(matches!(pair.server.poll(), Some(Incoming::Cancel(id)) if id == req.id()));
        }
        assert_eq!(notice(&[], &mut pair.server), 7);
        assert_eq!(
            reply(&[], &mut pair.server, reverse)
                .unwrap()
                .take(&RPC)
                .unwrap(),
            10
        );
        let (value, responder) = request(&[], &mut pair.server).take(&RPC).unwrap();
        assert_eq!(value, 11);
        responder.reply(12).unwrap();
        assert_eq!(
            reply(&[], &mut other, live).unwrap().take(&RPC).unwrap(),
            12
        );
        assert!(pair.server.poll().is_none());
        assert!(other.poll().is_none());
    }
}

#[test]
fn local_encoded_pressure_releases_bytes_on_dequeue() {
    const LARGE: Method<Vec<u8>, u64> = Method::new("test.bulk", 1);
    let mut pair = Pair::with_config(Mode::Encoded, |a, _| {
        a.limits.recv_buffered = 4096;
        a.limits.urgent_limit = 4096;
    });
    for prio in [Prio::Normal, Prio::Urgent] {
        let mut opts = call_opts(None);
        opts.prio = prio;
        for size in [3000, 8192] {
            let call = || pair.caller.call(pair.to_b, &LARGE, vec![1; size], opts);
            let first = call().unwrap();
            let bytes = pair.a.stats().recv_buffered;
            assert!(matches!(call(), Err(Error::Full)));
            assert_eq!(pair.a.stats().recv_buffered, bytes);
            let held = request(&[], &mut pair.server);
            let second = call().unwrap();
            drop(held);
            drop(request(&[], &mut pair.server));
            for id in [first, second] {
                assert!(matches!(
                    reply(&[], &mut pair.caller, id),
                    Err(Error::Rejected(RejectReason::Dropped))
                ));
            }
            assert_eq!(pair.a.stats().recv_buffered, 0);
            assert!(pair.caller.poll().is_none());
        }
    }
}
