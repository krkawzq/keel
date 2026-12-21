mod common;

use common::*;
use keel_link::{Error, Flush, Incoming, Prio, SendOpts};
use std::time::{Duration, Instant};

fn saturated(mode: Mode) -> Pair {
    Pair::with_config(mode, |a, _| {
        a.limits.send_high_water = 2048;
        a.limits.urgent_limit = 2048;
    })
}

fn deferred(prio: Prio) -> SendOpts {
    SendOpts {
        prio,
        flush: Flush::Defer,
    }
}

#[test]
#[ignore = "explicit wall-clock benchmark on a dedicated CPU"]
fn retry_latency() {
    for (mode, notify) in WIRES.into_iter().flat_map(|m| [(m, false), (m, true)]) {
        let Pair {
            a,
            b,
            mut caller,
            mut server,
            to_b,
            ..
        } = saturated(mode);
        let opts = deferred(Prio::Normal);
        let mut samples = Vec::new();
        let payload = vec![42; 1400];
        for i in 0..260 {
            caller.send(to_b, &BLOB, payload.clone(), opts).unwrap();
            let attempt = if notify {
                caller.send_notify(to_b, &BLOB, payload.clone(), opts)
            } else {
                caller.send(to_b, &BLOB, payload.clone(), opts)
            };
            assert!(matches!(attempt, Err(Error::Full)));
            let start = Instant::now();
            a.flush();
            let event = caller.poll_timeout(Some(Duration::from_millis(1)));
            assert_eq!(event.is_some(), notify);
            caller.send(to_b, &BLOB, payload.clone(), opts).unwrap();
            if i >= 10 {
                samples.push(start.elapsed().as_nanos());
            }
            for _ in 0..2 {
                assert!(matches!(next(&[&a, &b], &mut server), Incoming::Message(_)));
            }
        }
        samples.sort_unstable();
        println!(
            "{mode:?} notify={notify} n={} p50={}ns p99={}ns max={}ns",
            samples.len(),
            samples[125],
            samples[247],
            samples[249]
        );
    }
}

#[test]
fn send_ready_is_one_shot_per_sender_and_priority() {
    for mode in WIRES {
        let Pair {
            a,
            b: _receiver,
            mut caller,
            to_b,
            ..
        } = saturated(mode);
        let mut other = endpoint(&a, "other", 1, false);
        let mut wait = keel_link::WaitSet::new().unwrap();
        wait.add(caller.wait_fd()).unwrap();
        for prio in [Prio::Normal, Prio::Urgent] {
            let opts = deferred(prio);
            caller.send(to_b, &BLOB, vec![0; 1400], opts).unwrap();
            for sender in [&caller, &other, &caller] {
                assert!(matches!(
                    sender.send_notify_ref(to_b, &BLOB, &vec![0; 1400], opts),
                    Err(Error::Full)
                ));
            }
            assert_eq!(wait.wait(Some(Duration::ZERO)).unwrap(), 0);
            a.flush();
            assert_eq!(wait.wait(Some(TIMEOUT)).unwrap(), 1);
            for sender in [&mut caller, &mut other] {
                assert!(
                    matches!(sender.poll(), Some(Incoming::SendReady {peer, prio: p}) if peer == to_b.peer && p == prio)
                );
                assert!(sender.poll().is_none());
            }
            caller
                .send_notify(to_b, &BLOB, vec![0; 1400], opts)
                .unwrap();
            a.flush();
            assert!(caller.poll().is_none());
        }
    }
}

#[test]
fn terminal_full_and_disconnect_cannot_strand_send_waiters() {
    for mode in WIRES {
        let Pair {
            a,
            b: _receiver,
            mut caller,
            to_b,
            ..
        } = saturated(mode);
        let opts = deferred(Prio::Normal);
        assert!(matches!(
            caller.send_notify(to_b, &BLOB, vec![0; 4096], opts),
            Err(Error::TooLarge)
        ));
        caller.send(to_b, &BLOB, vec![0; 1400], opts).unwrap();
        assert!(matches!(
            caller.send_notify(to_b, &BLOB, vec![0; 1400], opts),
            Err(Error::Full)
        ));
        a.close_session(to_b.peer);
        assert!(matches!(caller.poll(), Some(Incoming::SendReady {peer, ..}) if peer == to_b.peer));
        assert!(caller.poll().is_none());
    }
}

#[test]
fn flush_racing_with_admission_either_sends_or_notifies() {
    for mode in WIRES {
        let Pair {
            a,
            b,
            mut caller,
            mut server,
            to_b,
            ..
        } = saturated(mode);
        let opts = deferred(Prio::Normal);
        for _ in 0..32 {
            caller.send(to_b, &BLOB, vec![0; 1400], opts).unwrap();
            let barrier = std::sync::Barrier::new(2);
            let result = std::thread::scope(|scope| {
                scope.spawn(|| {
                    barrier.wait();
                    a.flush();
                });
                barrier.wait();
                caller.send_notify(to_b, &BLOB, vec![0; 1400], opts)
            });
            let count = match result {
                Ok(()) => 2,
                Err(Error::Full) => {
                    assert!(matches!(caller.poll(), Some(Incoming::SendReady { .. })));
                    1
                }
                Err(e) => panic!("unexpected send failure: {e}"),
            };
            assert!(caller.poll().is_none());
            a.flush();
            for _ in 0..count {
                assert!(matches!(next(&[&a, &b], &mut server), Incoming::Message(_)));
            }
        }
    }
}

#[test]
fn closed_link_notifies_live_waiters_and_does_not_rebind_dropped_endpoints() {
    for mode in WIRES {
        let Pair {
            a,
            b: _receiver,
            mut caller,
            to_b,
            ..
        } = saturated(mode);
        let sender = endpoint(&a, "reused", 1, false);
        let opts = deferred(Prio::Normal);
        caller.send(to_b, &BLOB, vec![0; 1400], opts).unwrap();
        for ep in [&sender, &caller] {
            assert!(matches!(
                ep.send_notify(to_b, &BLOB, vec![0; 1400], opts),
                Err(Error::Full)
            ));
        }
        drop(sender);
        let mut replacement = endpoint(&a, "reused", 2, false);
        a.close();
        assert!(matches!(caller.poll(), Some(Incoming::SendReady {peer, ..}) if peer == to_b.peer));
        assert!(caller.poll().is_none());
        assert!(replacement.poll().is_none());
    }
}

#[test]
fn failed_admission_and_disconnect_return_call_capacity_and_wake_both_priorities() {
    for mode in WIRES {
        let Pair {
            a,
            b,
            mut caller,
            mut server,
            to_b,
            dir: _dir,
            ..
        } = Pair::with_config(mode, |a, _| {
            a.limits.max_calls = 1;
            a.limits.send_high_water = 128;
            a.limits.urgent_limit = 128;
        });
        let links = [&a, &b];
        let session = a.session(to_b.peer).unwrap();
        let normal = deferred(Prio::Normal);
        let urgent = deferred(Prio::Urgent);
        caller.send(to_b, &BLOB, vec![1; 64], normal).unwrap();

        // The normal queue has no room. Synchronous failures must not consume
        // the one available call slot or generate any asynchronous completion.
        for _ in 0..128 {
            assert!(matches!(
                caller.call(to_b, &RPC, 1, call_opts(Some(Instant::now() + TIMEOUT))),
                Err(Error::Full)
            ));
        }
        let old = caller
            .call(
                to_b,
                &RPC,
                2,
                keel_link::CallOpts {
                    prio: Prio::Urgent,
                    flush: Flush::Defer,
                    deadline: None,
                },
            )
            .unwrap();
        for opts in [normal, urgent] {
            assert!(matches!(
                caller.send_notify(to_b, &BLOB, vec![3; 64], opts),
                Err(Error::Full)
            ));
        }
        a.close_session(to_b.peer);
        let mut ready = [0; 2];
        let mut lost = 0;
        drive_until(&links, "replacement session", || {
            while let Some(event) = caller.poll() {
                match event {
                    Incoming::Reply {
                        call,
                        result: Err(Error::PeerLost),
                    } if call == old => lost += 1,
                    Incoming::SendReady { peer, prio } if peer == to_b.peer => {
                        ready[usize::from(prio == Prio::Urgent)] += 1;
                    }
                    other => panic!("unexpected event {other:?}"),
                }
            }
            (connected(&a, &b) && a.session(to_b.peer) != Some(session)).then_some(())
        });
        assert_eq!((ready, lost), ([1, 1], 1));

        let fresh = caller.call(to_b, &RPC, 4, call_opts(None)).unwrap();
        let (value, response) = request(&links, &mut server).take(&RPC).unwrap();
        assert_eq!(value, 4);
        response.reply(5).unwrap();
        assert_eq!(
            reply(&links, &mut caller, fresh)
                .unwrap()
                .take(&RPC)
                .unwrap(),
            5
        );
        assert!(caller.poll().is_none());
        assert!(server.poll().is_none());
    }
}

#[test]
#[ignore = "explicit wall-clock benchmark on a dedicated CPU"]
fn saturated_sender_fanout() {
    for count in [1, 128, 1024, 4096] {
        let mut pair = saturated(Mode::Unix);
        let mut senders: Vec<_> = (0..count)
            .map(|i| endpoint(&pair.a, &format!("sender-{i}"), 1, false))
            .collect();
        let opts = deferred(Prio::Normal);
        let mut samples = Vec::new();
        for _ in 0..7 {
            pair.caller
                .send(pair.to_b, &BLOB, vec![0; 1950], opts)
                .unwrap();
            let start = Instant::now();
            for _ in 0..2 {
                for sender in &senders {
                    assert!(matches!(
                        sender.send_notify(pair.to_b, &BLOB, vec![0; 64], opts),
                        Err(Error::Full)
                    ));
                }
            }
            samples.push(start.elapsed());
            pair.a.flush();
            for sender in &mut senders {
                assert!(matches!(sender.poll(), Some(Incoming::SendReady { .. })));
                assert!(sender.poll().is_none());
            }
            assert!(matches!(
                next(&[&pair.a, &pair.b], &mut pair.server),
                Incoming::Message(_)
            ));
        }
        samples.sort_unstable();
        eprintln!(
            "{count} senders median {:?} for two registration passes",
            samples[3]
        );
    }
}
