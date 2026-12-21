use std::time::{Duration, Instant};

use keel_link::{
    Addr, DialSpec, Endpoint, EndpointOpts, Error, Flush, Incoming, Link, LinkAddr, LinkConfig,
    Message, Prio, Retry, SendOpts,
};
use keel_router::defaults::{DefaultRouterPolicy, default_policy};
use keel_router::wire::{FENCE_NODE, NODE_HEARTBEAT, NodeHeartbeatMsg};
use keel_router::{IncarnationId, NodeId, Router, RouterBudget, RouterConfig, RouterEndpoint};

const BUDGET: RouterBudget = RouterBudget {
    incoming: 2,
    outbound: 1,
    decode_candidates: 2,
    prefill_admissions: 2,
};

fn heartbeat(id: u32) -> NodeHeartbeatMsg {
    NodeHeartbeatMsg {
        generation: 0,
        group_usage: Vec::new(),
        node_id: NodeId(id),
        incarnation: IncarnationId(1),
        preprocess: None,
        replicas: Vec::new(),
        transfer_lanes: Default::default(),
    }
}

fn endpoint(link: &Link) -> RouterEndpoint<DefaultRouterPolicy> {
    RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        link.clone(),
        link.endpoint("router", EndpointOpts::default()).unwrap(),
    )
}

fn fence(receiver: &mut Endpoint) -> Option<NodeId> {
    match receiver.poll()? {
        Incoming::Message(env) => Some(env.take(&FENCE_NODE).unwrap().node_id),
        other => panic!("expected fence message, got {other:?}"),
    }
}

#[test]
fn sends_make_progress_under_continuous_input_and_resume_in_order() {
    let link = Link::new(LinkConfig {
        name: "budget".into(),
        ..Default::default()
    })
    .unwrap();
    let mut router = endpoint(&link);
    let mut sender = link.endpoint("sender", Default::default()).unwrap();
    let addr = router.endpoint().addr();
    for id in 0..12 {
        sender
            .send(addr, &NODE_HEARTBEAT, heartbeat(id), SendOpts::default())
            .unwrap();
    }
    for id in 0..12 {
        let progress = router.poll_budgeted(BUDGET);
        assert_eq!(progress.received, if id < 6 { 2 } else { 0 });
        assert_eq!(progress.more, id < 11);
        assert_eq!(fence(&mut sender), Some(NodeId(id)));
        assert!(fence(&mut sender).is_none());
    }
    assert!(!router.has_pending_actions());
    assert_eq!(router.endpoint().pending(), 0);
}

fn remote_pair() -> (
    Link,
    Link,
    RouterEndpoint<DefaultRouterPolicy>,
    Endpoint,
    Addr,
) {
    let mut cfg = LinkConfig {
        name: "r".into(),
        ..Default::default()
    };
    cfg.limits.urgent_limit = 1024;
    let a = Link::new(cfg).unwrap();
    let b = Link::new(LinkConfig {
        name: "n".into(),
        listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
        ..Default::default()
    })
    .unwrap();
    let receiver = b.endpoint("receiver", Default::default()).unwrap();
    let peer = a
        .dial(DialSpec {
            name: b.name().into(),
            addr: b.local_addr().unwrap(),
            retry: Retry::Never,
        })
        .unwrap();
    let until = Instant::now() + Duration::from_secs(3);
    while a.session(peer).is_none() || b.session(b.peer(a.name())).is_none() {
        a.poll();
        b.poll();
        assert!(Instant::now() < until);
    }
    let addr = Addr {
        peer,
        ep: receiver.id(),
    };
    let router = endpoint(&a);
    (a, b, router, receiver, addr)
}

#[test]
fn full_target_cannot_starve_local_actions_or_lose_capacity_wake_at_slice_boundary() {
    let (a, b, mut router, mut receiver, addr) = remote_pair();
    let mut local = a.endpoint("local", Default::default()).unwrap();
    let fill: Message<Vec<u8>> = Message::new("fill", 1);
    let defer = SendOpts {
        prio: Prio::Urgent,
        flush: Flush::Defer,
    };
    router
        .endpoint()
        .send(addr, &fill, vec![0; 1024], defer)
        .unwrap();
    assert!(matches!(
        router.endpoint().send(addr, &fill, vec![1; 64], defer),
        Err(Error::Full)
    ));

    for id in 0..3 {
        router.router_mut().on_heartbeat(&heartbeat(id), Some(addr));
    }
    router
        .router_mut()
        .on_heartbeat(&heartbeat(99), Some(local.addr()));
    let first = router.poll_budgeted(BUDGET);
    assert!(first.more);
    assert_eq!(router.pending_actions_len(), 4);

    // Capacity returns while the original send pass is still being processed.
    a.flush();
    let next = router.poll_budgeted(BUDGET);
    assert_eq!(next.received, 1);
    assert!(next.more);
    assert!(router.poll_budgeted(BUDGET).more);
    assert!(router.poll_budgeted(BUDGET).more);
    assert_eq!(fence(&mut local), Some(NodeId(99)));
    for left in (0..3).rev() {
        let progress = router.poll_budgeted(BUDGET);
        assert_eq!(router.pending_actions_len(), left);
        assert_eq!(progress.more, left != 0);
    }
    let until = Instant::now() + Duration::from_secs(3);
    while receiver.pending() < 4 {
        a.poll();
        b.poll();
        assert!(Instant::now() < until);
    }
    let Some(Incoming::Message(env)) = receiver.poll() else {
        panic!("missing filler");
    };
    assert_eq!(env.take(&fill).unwrap().len(), 1024);
    for id in 0..3 {
        assert_eq!(fence(&mut receiver), Some(NodeId(id)));
    }
}

#[test]
fn blocked_only_work_parks_and_retries_at_an_absolute_deadline() {
    let (a, _b, mut router, _receiver, addr) = remote_pair();
    let fill: Message<Vec<u8>> = Message::new("fill", 1);
    router
        .endpoint()
        .send(
            addr,
            &fill,
            vec![0; 1024],
            SendOpts {
                prio: Prio::Urgent,
                flush: Flush::Defer,
            },
        )
        .unwrap();
    router.router_mut().on_heartbeat(&heartbeat(1), Some(addr));
    let before = Instant::now();
    let progress = router.poll_budgeted(BUDGET);
    let at = progress.deadline.unwrap();
    assert!(!progress.more);
    assert!(router.has_pending_actions());
    assert!(at >= before && at <= Instant::now() + Duration::from_millis(1));

    a.flush();
    let progress = router.poll_budgeted(BUDGET);
    assert_eq!(progress.received, 1);
    assert!(!progress.more);
    assert!(!router.has_pending_actions());
}

#[test]
fn runtime_continues_after_full_slice_without_a_tick() {
    use keel_router::RouterSource;
    use keel_runtime::{LoopConfig, LoopId, Runtime};
    let link = Link::new(LinkConfig {
        name: "runtime".into(),
        ..Default::default()
    })
    .unwrap();
    let router = endpoint(&link);
    let mut sender = link.endpoint("sender", Default::default()).unwrap();
    let addr = router.endpoint().addr();
    for id in 0..16 {
        sender
            .send(addr, &NODE_HEARTBEAT, heartbeat(id), SendOpts::default())
            .unwrap();
    }
    let rt = Runtime::builder()
        .add_loop(LoopConfig::current("one-unit").source_budget(1))
        .build()
        .unwrap();
    let handle = rt
        .loop_handle(LoopId(0))
        .attach(RouterSource::new(router, Duration::ZERO).with_budget(BUDGET));
    rt.block_on(LoopId(0), async {
        keel_runtime::timeout(Duration::from_secs(2), async {
            for id in 0..16 {
                loop {
                    if let Some(found) = fence(&mut sender) {
                        assert_eq!(found, NodeId(id));
                        break;
                    }
                    keel_runtime::sleep(Duration::from_micros(50)).await;
                }
            }
        })
        .await
        .unwrap();
    })
    .unwrap();
    handle.detach();
}

#[test]
#[ignore = "explicit wall-clock burst benchmark"]
fn burst_to_first_response_and_drain() {
    for explicit_budget in [false, true] {
        let link = Link::new(LinkConfig {
            name: "burst".into(),
            ..Default::default()
        })
        .unwrap();
        let mut router = endpoint(&link);
        let mut sender = link.endpoint("sender", Default::default()).unwrap();
        let mut first = Vec::new();
        let mut drain = Vec::new();
        for iteration in 0..260 {
            for id in 0..512 {
                sender
                    .send(
                        router.endpoint().addr(),
                        &NODE_HEARTBEAT,
                        heartbeat(id),
                        SendOpts::default(),
                    )
                    .unwrap();
            }
            let start = Instant::now();
            let mut more = if explicit_budget {
                router.poll_budgeted(RouterBudget::default()).more
            } else {
                router.poll();
                router.has_pending_actions()
            };
            assert!(sender.pending() > 0);
            let response = start.elapsed();
            while more {
                more = if explicit_budget {
                    router.poll_budgeted(RouterBudget::default()).more
                } else {
                    router.poll();
                    router.has_pending_actions()
                };
            }
            let elapsed = start.elapsed();
            if iteration >= 10 {
                first.push(response.as_nanos());
                drain.push(elapsed.as_nanos());
            }
            for id in 0..512 {
                assert_eq!(fence(&mut sender), Some(NodeId(id)));
            }
        }
        first.sort_unstable();
        drain.sort_unstable();
        println!(
            "explicit_budget={explicit_budget} burst=512 n=250 first_turn_p50={}ns first_turn_p99={}ns drain_p50={}ns drain_p99={}ns",
            first[125], first[247], drain[125], drain[247]
        );
    }
}
