use super::*;
use keel_router::wire::AdminReplicaRoleReq;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Recall {
    Ready,
    Late,
    Cancel,
}

#[test]
fn recall_prebound_decoder_before_producer_finishes_then_pull_on_sibling() {
    exercise_recall(Recall::Ready);
}

#[test]
fn recall_rechecks_a_decoder_that_registers_after_the_role_request() {
    exercise_recall(Recall::Late);
}

#[test]
fn cancelled_prebinding_settles_both_leases_when_release_ack_is_in_flight() {
    exercise_recall(Recall::Cancel);
}

fn exercise_recall(case: Recall) {
    let cfg = MockConfig {
        model_id: "recall".into(),
        page_tokens: 4,
        vocab_size: 64,
        max_seqs: 4,
        max_batch_tokens: 8,
        max_queue_depth: 1,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        scripted_tokens: Some(vec![11, 12, 13, 14, 15, 16]),
        ..Default::default()
    };
    let domain = Domain::of(&cfg.capabilities());
    let link = Link::new(LinkConfig {
        name: format!("recall-{case:?}"),
        ..Default::default()
    })
    .unwrap();
    let ep = link.endpoint("router", Default::default()).unwrap();
    let addr = ep.addr();
    let mut router = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        link.clone(),
        ep,
    );
    let mut gw = link.endpoint("gw", Default::default()).unwrap();
    let pool = make_mt_pool();
    let factory = Arc::new(DummyOutputFactory::new(cfg.vocab_size));
    let paused = Arc::new(AtomicBool::new(true));
    let held = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let build = |name: &str, role| {
        let fabric = Fabric::new(FabricConfig {
            name: name.into(),
            ..Default::default()
        })
        .unwrap();
        let layouts = Arc::new(Layouts::default());
        let cache = Arc::new(LocalCache::new(domain.clone()));
        let client = if role == ReplicaRole::Prefill {
            // Stop the third step after the lead trigger, with four published pages.
            spawn_gated_engine_client(
                cfg.clone(),
                GatedSlaveControl {
                    pause_after_steps: 2,
                    paused: paused.clone(),
                    held_steps: held.clone(),
                },
            )
        } else {
            spawn_mock_engine_client(cfg.clone())
        };
        let built = build_client_replica(
            client,
            &fabric,
            &layouts,
            &cache,
            32,
            4,
            role,
            role.can_decode().then(|| TierId::new("fast")),
            name,
        );
        NodeMaster::new(
            NodeMasterConfig {
                control_ep: name.into(),
                ..NodeMasterConfig::new(addr, format!("loopback:{name}"))
            },
            link.clone(),
            link.endpoint(name, Default::default()).unwrap(),
            fabric,
            layouts,
            &pool,
            pool.lane("stream").unwrap(),
            factory.clone(),
            vec![],
            vec![built.spec],
        )
        .unwrap()
    };
    let mut p = build(&format!("recall-p-{case:?}"), ReplicaRole::Prefill);
    let mut d1 = build(&format!("recall-d1-{case:?}"), ReplicaRole::Decode);
    let mut d2 = build(&format!("recall-d2-{case:?}"), ReplicaRole::Decode);
    register_nodes(&link, &mut router, &mut [&mut p, &mut d1]);
    let id = d1.replica_ids()[0];
    let job = make_job(
        9,
        "recall",
        "fast",
        &domain,
        (1..=22).collect(),
        6,
        IngressReturn {
            proc_name: link.name().into(),
            ep_id: gw.id().0,
            link_addr: None,
        },
    );
    submit_job_and_wait_reply(
        &link,
        &mut router,
        &mut [&mut p, &mut d1],
        &mut gw,
        addr,
        job,
    );
    let deadline = Instant::now() + Duration::from_secs(7);
    while held.load(Ordering::Acquire) == 0
        || p.pre_transfer_push_count() == 0
        || d1.active_decode_count() != 1
    {
        link.poll();
        router.poll();
        p.poll();
        d1.poll();
        assert!(
            Instant::now() < deadline,
            "missing prebinding before final step"
        );
        thread::yield_now();
    }
    assert_eq!(
        router.router().cluster().replica(id).unwrap().reserved_seqs,
        1
    );
    if case != Recall::Late {
        register_nodes(&link, &mut router, &mut [&mut d2]);
    }
    let generation = router
        .router_mut()
        .request_role_change(AdminReplicaRoleReq {
            restart: false,
            replica_id: id,
            expected_generation: 0,
            role: ReplicaRole::Prefill,
            tier: None,
        })
        .unwrap();
    if case == Recall::Late {
        // No alternate was available when the admission fence closed.
        // Registration must unblock this prebinding without producer progress.
        assert_eq!(router.router().cache().live_lease_count(), 2);
        register_nodes(&link, &mut router, &mut [&mut d2]);
    }
    if case == Recall::Cancel {
        // Dispatch the release to P, then cancel before the router can
        // observe a reply. A decoder acknowledgement cannot fence P's step.
        let producer = router
            .router()
            .cluster()
            .replica(p.replica_ids()[0])
            .unwrap();
        let lease = *producer.prefill_work.keys().next().unwrap();
        router.poll();
        link.poll();
        p.poll();
        router.router_mut().cancel_job(ReqId(9));
        router.router_mut().cancel_job(ReqId(9));
        assert_eq!(router.router().cache().live_lease_count(), 2);
        while router
            .router()
            .cluster()
            .replica(id)
            .unwrap()
            .role_generation
            != generation
        {
            link.poll();
            router.poll();
            p.poll();
            d1.poll();
            d2.poll();
            assert!(router.router().cache().lease_depth(lease).is_some());
            assert!(
                Instant::now() < deadline,
                "cancelled decoder remained bound to an unfinished producer"
            );
        }
        assert_eq!(d1.active_decode_count(), 0);
        assert_eq!(router.router().cache().live_lease_count(), 1);
        paused.store(false, Ordering::Release);
        while router.router().contains_request(ReqId(9))
            || ![&p, &d1, &d2].iter().all(|n| n.is_drained())
        {
            link.poll();
            router.poll();
            p.poll();
            d1.poll();
            d2.poll();
            assert!(
                Instant::now() < deadline,
                "cancelled prebinding did not retire"
            );
        }
        assert_eq!(router.router().cache().live_lease_count(), 0);
        assert_eq!(
            router.router().cluster().replica(id).unwrap().reserved_seqs,
            0
        );
        assert_eq!(d1.handoff_commit_received_count(), 0);
        assert_eq!(d2.handoff_commit_received_count(), 0);
        while let Some(event) = gw.poll() {
            assert!(!matches!(event, Incoming::StreamOpen(_)));
        }
        return;
    }
    loop {
        link.poll();
        router.poll();
        p.poll();
        d1.poll();
        d2.poll();
        assert_eq!(p.active_prefill_count(), 1);
        assert_eq!(d2.active_decode_count(), 0);
        let r = router.router().cluster().replica(id).unwrap();
        assert!(
            Instant::now() < deadline,
            "recall blocked: reserved={} pending={:?} prepared={} leases={}",
            r.reserved_seqs,
            r.pending_role,
            d1.active_decode_count(),
            router.router().cache().live_lease_count()
        );
        if r.role_generation == generation {
            assert_eq!(r.role, ReplicaRole::Prefill);
            assert_eq!(r.reserved_seqs, 0);
            assert_eq!(d1.active_decode_count(), 0);
            assert_eq!(router.router().cache().live_lease_count(), 1);
            break;
        }
        thread::yield_now();
    }
    paused.store(false, Ordering::Release);
    let deadline = Instant::now() + Duration::from_secs(8);
    while d2.active_decode_count() == 0 {
        link.poll();
        router.poll();
        p.poll();
        d1.poll();
        d2.poll();
        assert_eq!(d1.active_decode_count(), 0);
        assert!(Instant::now() < deadline, "no decode on the sibling");
        thread::yield_now();
    }
    let output = collect_sse_content_for_request(
        &link,
        &mut router,
        &mut [&mut p, &mut d1, &mut d2],
        &mut gw,
        ReqId(9),
        22,
        6,
    );
    assert_eq!(output, "t11 t12 t13 t14 t15 t16 ");
    assert_eq!(p.final_delta_push_count(), 0);
    assert_eq!(d1.handoff_commit_received_count(), 0);
    assert_eq!(router.router().cache().live_lease_count(), 0);
    for node in [&mut p, &mut d1, &mut d2] {
        assert_eq!(
            router
                .router()
                .cluster()
                .replica(node.replica_ids()[0])
                .unwrap()
                .effective_seqs(),
            0
        );
        node.shutdown(false);
    }
}
