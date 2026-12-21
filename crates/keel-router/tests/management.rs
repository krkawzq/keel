use keel_link::{Addr, EpId, Peer};
use keel_router::wire::*;
use keel_router::*;
use std::time::{Duration, Instant};

fn fixture() -> (Router<impl RouterPolicy>, NodeId) {
    let mut r = Router::new(defaults::default_policy(), RouterConfig::default())
        .with_node_assigner(|_: &NodeState, _: &ClusterState| Some(NodeAssignment::default()));
    let hello = r
        .on_node_hello(
            NodeHelloReq {
                node_name: "gpu rack".into(),
                proc_name: "worker".into(),
                control_ep: "node".into(),
                incarnation: IncarnationId(82),
                link_addr: None,
                transport_peer_addr: "loopback:session".into(),
                labels: Default::default(),
                role_hint: None,
                inventory: Default::default(),
                await_controller: false,
            },
            Some(Peer::LOCAL),
            Some(Addr {
                peer: Peer::LOCAL,
                ep: EpId::of("node"),
            }),
        )
        .unwrap();
    let node = hello.node_id;
    register(&mut r, node, 1);
    (r, node)
}

fn register(r: &mut Router<impl RouterPolicy>, node: NodeId, generation: u64) {
    r.register_node(
        RegisterNodeReq {
            node_id: Some(node),
            incarnation: IncarnationId(82),
            assignment_generation: generation,
            proc_name: "worker".into(),
            control_ep: "node".into(),
            link_addr: None,
            transport_peer_addr: "loopback:session".into(),
            host_mem_bytes: 0,
            preprocess: None,
            host_pools: vec![],
            frontier_pools: Vec::new(),
            replicas: vec![],
        },
        None,
        None,
    )
    .unwrap();
}

fn post(r: &mut Router<impl RouterPolicy>, op: &str, body: &str, status: u16) -> serde_json::Value {
    let out = r.manage(ManagementReq {
        method: "POST".into(),
        path: format!("/admin/v1/nodes/gpu%20rack/{op}"),
        body: body.to_string(),
    });
    assert_eq!(out.status, status, "{}", out.body);
    serde_json::from_str(&out.body).unwrap()
}

fn barrier(r: &mut Router<impl RouterPolicy>) -> DrainBarrier {
    r.take_actions()
        .into_iter()
        .find_map(|a| {
            if let RouterAction::PrepareStop { msg, .. } = a {
                Some(msg)
            } else {
                None
            }
        })
        .unwrap()
}

#[test]
fn interruption_invalidates_a_barrier_and_preserves_operation_identity() {
    let (mut r, node) = fixture();
    let cmd = r#"{"request_id":"hold","scope":"all","expected_generation":1}"#;
    let old = post(&mut r, "pause", cmd, 202);
    let first = barrier(&mut r);
    assert!(first.all);
    assert_eq!(post(&mut r, "pause", cmd, 202)["id"], old["id"]);
    post(&mut r, "resume", cmd, 409);
    post(&mut r, "resume", "{}", 202);
    assert_eq!(
        r.operation(first.operation).unwrap().state,
        OperationState::Cancelled
    );
    post(&mut r, "pause", "{}", 202);
    let next = barrier(&mut r);
    r.on_stop_ready(first);
    assert_eq!(r.current_operation(node), Some(next.operation));
    assert!(!next.all);
    r.on_stop_ready(next);
    assert_eq!(
        r.cluster().node(node).unwrap().lifecycle,
        NodeLifecycle::Paused
    );
    post(&mut r, "resume", "{}", 202);
    assert_eq!(
        r.cluster().node(node).unwrap().lifecycle,
        NodeLifecycle::Active
    );
}

#[test]
fn restart_waits_for_the_matching_stopped_and_registered_generations() {
    let (mut r, node) = fixture();
    post(&mut r, "restart-workload", r#"{"cache":"discard"}"#, 202);
    let b = barrier(&mut r);
    r.on_stop_ready(b);
    assert!(r.cancel_operation(b.operation).is_err());
    let mut ack = WorkloadStoppedMsg {
        node_id: node,
        incarnation: b.incarnation,
        generation: 0,
    };
    r.on_workload_stopped(ack.clone(), None);
    assert_eq!(
        r.cluster().node(node).unwrap().lifecycle,
        NodeLifecycle::Stopping
    );
    ack.generation = 1;
    r.on_workload_stopped(ack.clone(), None);
    assert_eq!(
        r.operation(b.operation).unwrap().phase,
        OperationPhase::Starting
    );
    r.on_workload_stopped(ack, None);
    register(&mut r, node, 2);
    assert_eq!(
        r.operation(b.operation).unwrap().state,
        OperationState::Succeeded
    );
    post(&mut r, "cordon", r#"{"expected_generation":1}"#, 409);
    post(&mut r, "cordon", r#"{"expected_epoch":"0"}"#, 409);
}

#[test]
fn loss_closes_the_operation_once_and_invalidates_expired_watch_cursors() {
    let (mut r, node) = fixture();
    r.configure_history(3);
    let before = r.event_sequence();
    post(&mut r, "pause", "{}", 202);
    let old = barrier(&mut r);
    r.retire_nodes(&[node, node], NodeLossReason::HeartbeatTimeout);
    let after = r.event_sequence();
    r.on_stop_ready(old);
    r.on_node_down(node);
    assert_eq!(after, r.event_sequence());
    assert_eq!(
        r.operation(old.operation).unwrap().state,
        OperationState::Failed
    );
    assert_eq!(r.retired_nodes().len(), 1);
    assert!(r.events_since(None, Some(before)).reset);
    assert!(r.events_since(Some(0), Some(after)).reset);
    let events = r.events_since(Some(r.master_epoch()), Some(after - 3));
    assert_eq!(events.events.len(), 3);
    assert!(!events.reset);
}

#[test]
fn abort_restores_cordon_and_force_requires_a_stop_ack() {
    let (mut r, node) = fixture();
    post(&mut r, "cordon", "{}", 202);
    let op = post(
        &mut r,
        "drain",
        r#"{"timeout_ms":0,"on_timeout":"abort"}"#,
        202,
    );
    assert_eq!(op["state"], "TimedOut");
    assert_eq!(
        r.cluster().node(node).unwrap().lifecycle,
        NodeLifecycle::Cordoned
    );
    let op = post(
        &mut r,
        "drain",
        r#"{"timeout_ms":0,"on_timeout":"force"}"#,
        202,
    );
    assert_eq!(op["phase"], "Stopping");
    r.on_workload_stopped(
        WorkloadStoppedMsg {
            node_id: node,
            incarnation: IncarnationId(82),
            generation: 1,
        },
        None,
    );
    assert_eq!(
        r.cluster().node(node).unwrap().lifecycle,
        NodeLifecycle::Stopped
    );
}

#[test]
fn suspect_recovery_does_not_clear_an_admin_cordon() {
    struct Grace;
    impl NodeLifecyclePolicy for Grace {
        fn on_suspect(&self, _: &NodeState) -> Duration {
            Duration::from_secs(60)
        }
    }
    let (mut r, node) = fixture();
    r.set_lifecycle_policy(Grace);
    post(&mut r, "cordon", "{}", 202);
    r.cluster_mut().node_mut(node).unwrap().last_heartbeat =
        Instant::now() - Duration::from_secs(50);
    r.step();
    assert_eq!(
        r.runtime_state(r.cluster().node(node).unwrap())
            .connectivity,
        ConnectivityState::Suspect
    );
    r.apply_heartbeat(&NodeHeartbeatMsg {
        generation: 1,
        group_usage: Vec::new(),
        node_id: node,
        preprocess: None,
        replicas: vec![],
        incarnation: IncarnationId(82),
        transfer_lanes: Default::default(),
    });
    assert_eq!(
        r.cluster().node(node).unwrap().lifecycle,
        NodeLifecycle::Cordoned
    );
}

#[test]
fn standby_requires_an_assignment_and_stale_heartbeats_do_not_refresh_it() {
    let (mut router, node) = fixture();
    let pinned = router.cluster().node(node).unwrap().identity();
    let epoch = router.master_epoch();
    let initial = router.cluster().node(node).unwrap().last_heartbeat;
    let outcome = router.apply_heartbeat(&NodeHeartbeatMsg {
        generation: 0,
        node_id: node,
        incarnation: pinned.instance.incarnation,
        group_usage: vec![],
        preprocess: None,
        replicas: vec![],
        transfer_lanes: Default::default(),
    });
    assert_eq!(outcome, HeartbeatOutcome::IgnoredGeneration);
    assert_eq!(router.cluster().node(node).unwrap().last_heartbeat, initial);
    assert!(
        router
            .submit_for(epoch.wrapping_add(1), pinned, NodeCommand::Cordon)
            .is_err()
    );
    let id = router
        .submit_for(
            epoch,
            pinned,
            NodeCommand::Drain(DrainSpec {
                cache: CacheDisposition::Discard,
                ..Default::default()
            }),
        )
        .unwrap();
    let b = barrier(&mut router);
    router.on_stop_ready(b);
    router.on_workload_stopped(
        WorkloadStoppedMsg {
            node_id: node,
            incarnation: b.incarnation,
            generation: b.generation,
        },
        None,
    );
    assert_eq!(
        router.operation(id).unwrap().state,
        OperationState::Succeeded
    );
    let start = router
        .submit_for(epoch, pinned, NodeCommand::Start(None))
        .unwrap();
    assert_eq!(router.operation(start).unwrap().generation, 2);
    assert!(
        router
            .submit_for(epoch, pinned, NodeCommand::Cordon)
            .is_err()
    );
    let stop = router
        .submit_command(node, NodeCommand::Drain(DrainSpec::default()))
        .unwrap();
    assert_eq!(
        router.operation(start).unwrap().state,
        OperationState::Cancelled
    );
    assert_eq!(
        router.operation(stop).unwrap().phase,
        OperationPhase::Stopping
    );
    router.on_workload_stopped(
        WorkloadStoppedMsg {
            node_id: node,
            incarnation: b.incarnation,
            generation: 2,
        },
        None,
    );
    assert_eq!(
        router.operation(stop).unwrap().state,
        OperationState::Succeeded
    );
    assert!(
        router
            .events_since(Some(epoch), None)
            .events
            .iter()
            .any(|event| event.kind == ClusterEventKind::WorkloadStopped && event.generation == 2)
    );
}
