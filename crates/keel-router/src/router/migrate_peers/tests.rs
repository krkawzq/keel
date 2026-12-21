use super::*;
use crate::policy::defaults::{DefaultRouterPolicy, default_policy};
use crate::wire::{NODE_HOOK_REPORT, NodeHookReport};
use keel_link::{Link, LinkAddr, LinkConfig};

fn master(name: &str, node: &Link) -> RouterEndpoint<DefaultRouterPolicy> {
    let link = Link::new(LinkConfig {
        name: name.into(),
        ..Default::default()
    })
    .unwrap();
    if name == "target" {
        link.peer("other");
    }
    let peer = link
        .dial(keel_link::DialSpec {
            name: node.name().into(),
            addr: node.local_addr().unwrap(),
            retry: keel_link::Retry::Never,
        })
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while link.session(peer).is_none() || node.session(node.peer(name)).is_none() {
        link.poll();
        node.poll();
        assert!(Instant::now() < deadline);
    }
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let addr = Addr {
        peer,
        ep: EpId::of("control"),
    };
    router
        .register_node(
            RegisterNodeReq {
                proc_name: node.name().into(),
                control_ep: "control".into(),
                link_addr: None,
                transport_peer_addr: "loopback:worker".into(),
                host_mem_bytes: 0,
                preprocess: None,
                host_pools: vec![],
                frontier_pools: vec![],
                replicas: vec![],
                node_id: None,
                incarnation: IncarnationId(441),
                assignment_generation: 0,
            },
            Some(peer),
            Some(addr),
        )
        .unwrap();
    let ep = link.endpoint("router", Default::default()).unwrap();
    RouterEndpoint::new(router, link, ep)
}

fn pair() -> (
    Link,
    Endpoint,
    RouterEndpoint<DefaultRouterPolicy>,
    RouterEndpoint<DefaultRouterPolicy>,
    WorkerManifest,
) {
    let node = Link::new(LinkConfig {
        name: "worker".into(),
        listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
        ..Default::default()
    })
    .unwrap();
    let worker = node.endpoint("control", Default::default()).unwrap();
    let a = master("source", &node);
    let b = master("target", &node);
    let transfer = WorkerTransfer {
        cluster: u128::MAX,
        attempt: 77,
        source_epoch: a.router.master_epoch(),
        target_epoch: b.router.master_epoch(),
        term: 11,
    };
    let manifest = a.migration_workers(transfer).unwrap();
    (node, worker, a, b, manifest)
}

#[test]
fn tcp_barriers_replay_reports_and_gate_effects() {
    let (node, mut worker, mut a, mut b, manifest) = pair();
    let key = manifest.lanes().next().unwrap();
    let old = manifest.lanes[0].source;
    let from = Addr {
        peer: node.peer("source"),
        ep: EpId::of("router"),
    };
    let to = Addr {
        peer: node.peer("target"),
        ep: EpId::of("router"),
    };
    let deadline = Instant::now() + Duration::from_secs(5);
    let encoded = postcard::to_allocvec(&manifest).unwrap();
    b.migration_accept_workers(postcard::from_bytes(&encoded).unwrap())
        .unwrap();
    assert!(b.migration_verify_workers().is_err());
    assert!(
        b.migration_gateway_peer("worker", Incarnation(0), old)
            .is_err()
    );
    let action = |id| RouterAction::CancelOnNode {
        node_id: key.node_id,
        msg: CancelOnNodeMsg {
            req_id: ReqId(id),
            replica_id: None,
        },
    };
    a.router.actions.push(action(1));
    a.flush_actions(0, &mut || false);
    std::mem::swap(&mut a.outbox.deferred, &mut a.outbox.pending);
    a.router.actions.push(action(2));
    a.flush_actions(0, &mut || false);
    a.router.actions.push(action(3));
    let mut effects = a.export_effects(Instant::now()).unwrap();
    b.import_effects(&effects, Instant::now()).unwrap();
    effects.push(0);
    assert!(b.import_effects(&effects, Instant::now()).is_err());
    assert!(!b.flush_actions(10, &mut || false));
    assert_eq!(b.pending_actions_len(), 3);
    std::thread::scope(|scope| {
        let (commit, grant) = std::sync::mpsc::channel();
        let (bound, ready) = std::sync::mpsc::channel();
        let source = scope.spawn(move || {
            a.migration_prepare_workers(
                manifest,
                "target@tcp:127.0.0.1:1".into(),
                "router".into(),
                deadline,
            )
            .unwrap();
            a.migration_seal_workers(deadline).unwrap();
            assert_eq!(a.hook_reports().len(), 1);
            assert!(!a.flush_actions(10, &mut || false));
            ready.recv_timeout(Duration::from_secs(5)).unwrap();
            assert!(!a.migration_activate_slice(Instant::now()).unwrap());
            commit.send(()).unwrap();
            a.migration_activate_workers(deadline).unwrap();
            assert!(a.migration_abort_workers(deadline).is_err());
        });
        let fake = scope.spawn(|| {
            let mut output = vec![];
            let report = NodeHookReport {
                node_id: key.node_id,
                incarnation: key.incarnation,
                generation: key.generation,
                hooks: vec![],
            };
            loop {
                assert!(Instant::now() < deadline);
                node.poll();
                let Some(Incoming::Message(msg)) = worker.poll() else {
                    std::thread::yield_now();
                    continue;
                };
                let reply = |to, phase| {
                    worker
                        .send(to, &RECEIPT, Receipt { key, phase }, Default::default())
                        .unwrap()
                };
                if msg.method() == BOUND.id() {
                    assert_eq!(msg.from(), to);
                    assert_eq!(msg.take(&BOUND).unwrap(), key);
                    reply(from, Phase::Prepared);
                } else if msg.method() == CANCEL_ON_NODE.id() {
                    assert_eq!(msg.from(), to);
                    output.push(msg.take(&CANCEL_ON_NODE).unwrap().req_id.0);
                    if output.len() == 3 {
                        break;
                    }
                } else {
                    assert_eq!(msg.from(), from);
                    let command = msg.take(&HANDOFF).unwrap();
                    assert_eq!(command.key, key);
                    match command.action {
                        Action::Prepare { .. } => {
                            worker
                                .send(to, &BIND, Key { term: 12, ..key }, Default::default())
                                .unwrap();
                            worker.send(to, &BIND, key, Default::default()).unwrap();
                        }
                        Action::Seal => {
                            worker
                                .send(from, &NODE_HOOK_REPORT, report.clone(), Default::default())
                                .unwrap();
                            reply(from, Phase::Sealed);
                        }
                        Action::Activate => {
                            reply(to, Phase::Active);
                            reply(from, Phase::Active);
                            worker
                                .send(to, &NODE_HOOK_REPORT, report.clone(), Default::default())
                                .unwrap();
                            reply(to, Phase::CaughtUp);
                        }
                        Action::Abort => panic!("unexpected abort"),
                    }
                }
            }
            assert_eq!(output, [1, 2, 3]);
        });
        while !b.migration_poll_passive().unwrap() {
            assert!(Instant::now() < deadline);
        }
        let remap = b.migration_verify_workers().unwrap();
        assert_ne!(remap[&old], old);
        assert_eq!(
            remap[&old],
            b.migration_gateway_peer("worker", node.incarnation(), old)
                .unwrap()
        );
        b.migration_check_rebound_workers().unwrap();
        assert!(!b.migration_replay_slice(Instant::now()).unwrap());
        bound.send(()).unwrap();
        grant.recv_timeout(Duration::from_secs(5)).unwrap();
        b.migration_wait_workers(deadline).unwrap();
        assert_eq!(b.hook_reports().len(), 1);
        b.flush_actions(10, &mut || false);
        b.link.poll();
        fake.join().unwrap();
        source.join().unwrap();
    });
}

#[test]
fn abort_after_timeout_requires_the_matching_resume() {
    let (node, mut worker, mut a, mut b, manifest) = pair();
    let key = manifest.lanes().next().unwrap();
    let mut duplicate = manifest.clone();
    duplicate.lanes.push(duplicate.lanes[0].clone());
    assert!(b.migration_accept_workers(duplicate).is_err());
    b.migration_accept_workers(manifest.clone()).unwrap();
    assert!(
        a.migration_prepare_workers(
            manifest,
            "bad".into(),
            "router".into(),
            Instant::now() + Duration::from_millis(30)
        )
        .is_err()
    );
    let deadline = Instant::now() + Duration::from_secs(5);
    std::thread::scope(|scope| {
        let abort = scope.spawn(|| a.migration_abort_workers(deadline));
        loop {
            assert!(Instant::now() < deadline);
            node.poll();
            let Some(Incoming::Message(msg)) = worker.poll() else {
                continue;
            };
            let from = msg.from();
            let command = msg.take(&HANDOFF).unwrap();
            if command.action == Action::Abort {
                let stale = Key {
                    attempt: key.attempt + 1,
                    ..key
                };
                worker
                    .send(
                        from,
                        &RECEIPT,
                        Receipt {
                            key: stale,
                            phase: Phase::Resumed,
                        },
                        Default::default(),
                    )
                    .unwrap();
                worker
                    .send(
                        from,
                        &RECEIPT,
                        Receipt {
                            key,
                            phase: Phase::Resumed,
                        },
                        Default::default(),
                    )
                    .unwrap();
                node.poll();
                break;
            }
        }
        abort.join().unwrap().unwrap();
    });
    b.migration_abort_workers(deadline).unwrap();
    assert!(a.worker_handoff.is_none() && b.worker_handoff.is_none());
}

#[test]
fn stale_identity_cannot_release_a_worker_barrier() {
    let (_node, _worker, _source, mut target, manifest) = pair();
    let lane = manifest.lanes[0].clone();
    let key = lane.key;
    let addr = target.node_control_addr(key.node_id).unwrap();
    let session = target.link.session(addr.peer).unwrap().0;
    target.migration_accept_workers(manifest).unwrap();
    target
        .worker_handoff
        .as_mut()
        .unwrap()
        .bindings
        .insert(key.node_id, (addr, session));
    target.migration_check_rebound_workers().unwrap();
    target
        .router
        .cluster
        .node_mut(key.node_id)
        .unwrap()
        .assignment_generation += 1;
    assert!(target.migration_check_rebound_workers().is_err());
    let state = target.worker_handoff.as_mut().unwrap();
    state.stage = Stage::Receiving;
    state.receipt(
        addr,
        SessionId(session.0.wrapping_add(1)),
        Receipt {
            key,
            phase: Phase::Active,
        },
    );
    state.receipt(
        addr,
        session,
        Receipt {
            key: Key { term: 12, ..key },
            phase: Phase::Active,
        },
    );
    assert!(state.active.is_empty());
    state.receipt(
        addr,
        session,
        Receipt {
            key,
            phase: Phase::CaughtUp,
        },
    );
    assert!(state.check().is_err());
    assert!(state.receipts.is_empty());
    assert!(target.migration_abort_workers(Instant::now()).is_err());
}

#[test]
fn abort_retires_only_lost_lanes_and_waits_for_every_survivor() {
    let (node, mut worker, mut a, _b, manifest) = pair();
    let failed = Link::new(LinkConfig {
        name: "lost".into(),
        listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
        ..Default::default()
    })
    .unwrap();
    let _ep = failed.endpoint("control", Default::default()).unwrap();
    let peer = a
        .link
        .dial(keel_link::DialSpec {
            name: failed.name().into(),
            addr: failed.local_addr().unwrap(),
            retry: keel_link::Retry::Never,
        })
        .unwrap();
    let end = Instant::now() + Duration::from_secs(5);
    while a.link.session(peer).is_none() || failed.session(failed.peer(a.link.name())).is_none() {
        a.link.poll();
        failed.poll();
        assert!(Instant::now() < end);
    }
    a.router
        .register_node(
            RegisterNodeReq {
                proc_name: failed.name().into(),
                control_ep: "control".into(),
                link_addr: None,
                transport_peer_addr: "loopback:lost".into(),
                host_mem_bytes: 0,
                preprocess: None,
                host_pools: vec![],
                frontier_pools: vec![],
                replicas: vec![],
                node_id: None,
                incarnation: IncarnationId(442),
                assignment_generation: 0,
            },
            Some(peer),
            Some(Addr {
                peer,
                ep: EpId::of("control"),
            }),
        )
        .unwrap();
    a.sessions = super::super::session::NodeSessions::new(&a.router.cluster, &a.link);
    let roster = a.migration_workers(manifest.transfer).unwrap();
    let dead = roster
        .lanes
        .iter()
        .find(|l| l.source.peer == peer)
        .unwrap()
        .key
        .node_id;
    let survivor = manifest.lanes[0].key;
    assert_eq!(roster.lanes.len(), 2);
    // Both may have consumed Seal but only one can acknowledge rollback.
    let mut state = WorkerHandoff::new(roster, Stage::Sealing);
    state.sent.extend([dead, survivor.node_id]);
    a.worker_handoff = Some(state);
    a.link.close_session(peer);
    assert!(
        !a.migration_abort_slice(Instant::now() + Duration::from_millis(10))
            .unwrap()
    );
    assert!(!a.router.cluster.node(dead).is_some_and(|n| n.healthy));
    assert!(a.router.cluster.node(survivor.node_id).unwrap().healthy);
    let state = a.worker_handoff.as_ref().unwrap();
    assert!(state.receipts.is_empty());
    assert_eq!(state.sent, HashSet::from([survivor.node_id]));
    assert!(state.blocks_dispatch());
    let mut acked = false;
    while !a
        .migration_abort_slice(Instant::now() + Duration::from_millis(2))
        .unwrap()
    {
        assert!(Instant::now() < end);
        node.poll();
        if let Some(Incoming::Message(env)) = worker.poll() {
            let from = env.from();
            let cmd = env.take(&HANDOFF).unwrap();
            assert_eq!(cmd.action, Action::Abort);
            assert_eq!(cmd.key, survivor);
            if !acked {
                worker
                    .send(
                        from,
                        &RECEIPT,
                        Receipt {
                            key: survivor,
                            phase: Phase::Resumed,
                        },
                        Default::default(),
                    )
                    .unwrap();
                acked = true;
            }
        }
    }
    assert!(acked && a.worker_handoff.is_none());
}

#[test]
fn passive_worker_loss_fails_before_copy_and_gateway_loss_sticks_across_replay() {
    let (_node, _worker, _a, mut b, manifest) = pair();
    let key = manifest.lanes[0].key;
    let addr = b.node_control_addr(key.node_id).unwrap();
    let session = b.link.session(addr.peer).unwrap();
    b.migration_accept_workers(manifest).unwrap();
    b.worker_handoff
        .as_mut()
        .unwrap()
        .bindings
        .insert(key.node_id, (addr, session.0));
    b.link.close_session(addr.peer);
    assert!(b.migration_poll_passive().is_err());

    let (_node, _worker, _a, mut b, manifest) = pair();
    let key = manifest.lanes[0].key;
    let addr = b.node_control_addr(key.node_id).unwrap();
    let session = b.link.session(addr.peer).unwrap();
    b.migration_accept_workers(manifest).unwrap();
    b.worker_handoff
        .as_mut()
        .unwrap()
        .bindings
        .insert(key.node_id, (addr, session.0));
    let gw = Link::new(LinkConfig {
        name: "old-gateway".into(),
        listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
        ..Default::default()
    })
    .unwrap();
    let peer = b
        .link
        .dial(keel_link::DialSpec {
            name: gw.name().into(),
            addr: gw.local_addr().unwrap(),
            retry: keel_link::Retry::Never,
        })
        .unwrap();
    let end = Instant::now() + Duration::from_secs(5);
    while b.link.session(peer).is_none() {
        b.link.poll();
        gw.poll();
        assert!(Instant::now() < end);
    }
    let gw_session = b.link.session(peer).unwrap();
    b.gateways
        .claim(
            Addr {
                peer,
                ep: EpId::of("gateway"),
            },
            Some(gw_session),
            crate::wire::GatewayClaim {
                gateway_id: 1,
                instance: 101,
                previous: None,
            },
        )
        .unwrap();
    assert!(!b.migration_replay_slice(Instant::now()).unwrap());
    let state = b.worker_handoff.as_mut().unwrap();
    for phase in [Phase::Active, Phase::CaughtUp] {
        state.receipt(addr, session.0, Receipt { key, phase });
    }
    // Losing the live registration must not shrink the expected replay set.
    b.link.close_session(peer);
    b.disconnect_session(peer, gw_session.0);
    assert!(b.migration_replay_slice(end).is_err());
    assert!(b.worker_handoff.as_ref().unwrap().blocks_dispatch());
}
