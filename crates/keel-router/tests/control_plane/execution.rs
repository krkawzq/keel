//! Cross-node publication, rollback and concurrent maintenance barriers.
use super::*;
use keel_router::wire::{ManagedRegistration, NativeRegistration, WorkloadStoppedMsg};
use keel_router::{
    CacheDisposition, DrainSpec, DrainTarget, ExecutionGroup, MemberAssignment, MemberPlan,
    NodeAssigner, NodeCommand, OperationState, Parallelism,
};

type TestRouter = Router<defaults::DefaultRouterPolicy>;

fn hello(name: &str, incarnation: u64) -> NodeHelloReq {
    NodeHelloReq {
        node_name: name.into(),
        incarnation: IncarnationId(incarnation),
        proc_name: name.into(),
        control_ep: "node".into(),
        link_addr: None,
        transport_peer_addr: String::new(),
        labels: Default::default(),
        role_hint: None,
        inventory: sample_inventory(1),
        await_controller: false,
    }
}
fn batch(nodes: [&NodeState; 2]) -> Vec<(NodeId, NodeAssignment)> {
    let group = ExecutionGroup {
        name: "pair".into(),
        epoch: 1,
        rendezvous: None,
        parallelism: Parallelism {
            pp: 2,
            ..Default::default()
        },
        members: nodes
            .iter()
            .enumerate()
            .map(|(i, n)| MemberPlan {
                node: n.id,
                incarnation: n.incarnation,
                devices: vec!["gpu-0".into()],
                ranks: vec![i as u32],
            })
            .collect(),
        collectives: Default::default(),
    };
    nodes
        .iter()
        .enumerate()
        .map(|(i, n)| {
            (
                n.id,
                NodeAssignment {
                    replicas: vec![AssignedReplicaSpec {
                        ep_name: "pair".into(),
                        role: ReplicaRole::Hybrid,
                        tier: Some(TierId::new("fast")),
                        execution: MemberAssignment {
                            group: group.clone(),
                            member: i as u32,
                        },
                        extra_config_json: String::new(),
                    }],
                    ..Default::default()
                },
            )
        })
        .collect()
}

struct Pair;
impl NodeAssigner for Pair {
    fn plan_node_assignment(&mut self, _: &NodeState, _: &ClusterState) -> Option<NodeAssignment> {
        None
    }
    fn plan_assignments(
        &mut self,
        n: &NodeState,
        c: &ClusterState,
        _: &dyn Fn(&NodeState) -> bool,
    ) -> Result<Vec<(NodeId, NodeAssignment)>, String> {
        Ok(if n.name == "member" {
            batch([c.all_nodes().find(|n| n.name == "head").unwrap(), n])
        } else {
            Vec::new()
        })
    }
}

fn start() -> (TestRouter, NodeId, NodeId) {
    let mut r =
        Router::new(defaults::default_policy(), Default::default()).with_node_assigner(Pair);
    let a = r.on_node_hello(hello("head", 1), None, None).unwrap();
    assert!(a.assignment.is_none());
    let b = r.on_node_hello(hello("member", 2), None, None).unwrap();
    let follower = &b.assignment.unwrap().replicas[0].execution;
    let [RouterAction::AssignNodeSpec { node_id, cmd }] = &r.take_actions()[..] else {
        panic!("missing coordinator launch")
    };
    assert_eq!(*node_id, a.node_id);
    assert_eq!(cmd.assignment.replicas[0].execution.group, follower.group);
    assert!(!follower.is_coordinator());
    assert_eq!(
        postcard::from_bytes::<NodeAssignment>(&postcard::to_stdvec(&cmd.assignment).unwrap())
            .unwrap(),
        cmd.assignment
    );
    (r, a.node_id, b.node_id)
}
fn register(r: &TestRouter, id: NodeId, replicas: Vec<ReplicaRegistration>) -> RegisterNodeReq {
    let n = r.cluster().node(id).unwrap();
    RegisterNodeReq {
        node_id: Some(id),
        incarnation: n.incarnation,
        assignment_generation: n.assignment_generation,
        ..register_req(&n.proc_name, None, vec![], replicas)
    }
}
fn managed() -> ReplicaRegistration {
    ReplicaRegistration::Managed(ManagedRegistration {
        base_slots_per_kind: vec![],
        active_slots_per_kind: vec![],
        ep_name: "pair".into(),
        role: ReplicaRole::Hybrid,
        tier: Some(TierId::new("fast")),
        capabilities: test_caps("model", 8),
        slots_per_kind: vec![32],
        exports: vec![],
        receipt: None,
    })
}

fn native() -> ReplicaRegistration {
    use keel_engine_protocol::*;
    ReplicaRegistration::Private(NativeRegistration {
        ep_name: "pair".into(),
        role: ReplicaRole::Hybrid,
        tier: Some(TierId::new("fast")),
        receipt: Registration {
            identity: ModelIdentity {
                engine_name: "test".into(),
                build_id: "test".into(),
                model_id: "model".into(),
                model_revision: "1".into(),
                weights_fingerprint: "weights".into(),
                tokenizer_id: "tok".into(),
                control_tokens_digest: "ctl".into(),
                vocab_size: 1024,
                numerical_config: "fp16".into(),
                active_adapter: None,
                world_size: 1,
                tp_size: 1,
                pp_size: 1,
                synthetic: true,
                prefix_fingerprint: String::new(),
                handoff_fingerprint: String::new(),
            },
            execution: ExecutionSpec::Request(RequestExecutionSpec {
                max_active: 2,
                max_queued: 0,
                max_delta_tokens: 1,
                resume: ResumeSupport::None,
            }),
            roles: vec![ExecutionRole::Generate],
            cache: CacheSpec {
                authority: CacheAuthority::Private,
                observation_feed: false,
                supports_snapshots: false,
                supports_prefix_reuse: false,
                supports_persistence: false,
                supports_replay: false,
                supports_handoff: false,
                tenant_isolation: true,
            },
            backing: BackingOwnership::Internal,
            movement: MovementSpec {
                kind: MovementKind::None,
                prefix_copy: false,
                live_handoff: false,
                host_store_load: false,
                early_range_copy: false,
            },
            generation: GenerationCapabilities {
                supports_penalties: false,
                supports_min_p: false,
                supports_token_filter: false,
                supports_control_gate: false,
                supports_constraints: vec![],
                max_top_logprobs: 0,
                exact_resume: false,
                rng_algo: "test".into(),
            },
            aux: AuxCapabilities {
                independent_execution: false,
                max_concurrency: 0,
                input_formats: vec![],
                required_components: vec![],
            },
            limits: LocalLimits::default(),
            kv_kinds: vec![],
            captured_shapes: None,
        },
    })
}

#[test]
fn coordinator_registration_is_invisible_until_last_member_and_cordons_propagate() {
    for profile in [managed(), native()] {
        let (mut r, head, peer) = start();
        let reg = r
            .register_node(register(&r, head, vec![profile]), None, None)
            .unwrap();
        let replica = reg.replicas[0].replica_id;
        let ready = |r: &TestRouter| {
            let info = r.cluster_info();
            info.routes.len() + info.local_routes.len()
        };
        assert_eq!(ready(&r), 0);
        assert_eq!(r.execution_group(replica).unwrap().world_size(), 2);
        assert_ne!(r.available_permits(replica), Some(2));
        r.register_node(register(&r, peer, vec![]), None, None)
            .unwrap();
        assert_eq!(ready(&r), 1);
        let preview = r.manage(keel_router::wire::ManagementReq {
            method: "POST".into(),
            path: "/admin/v1/nodes/member/drain/preview".into(),
            body: r#"{"cache":"discard"}"#.into(),
        });
        assert_eq!(preview.status, 200, "{}", preview.body);
        let data: serde_json::Value = serde_json::from_str(&preview.body).unwrap();
        assert!(
            data["lost_routes"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v == "model:decode:fast"),
            "{data}"
        );
        if let Some(permits) = r.available_permits(replica) {
            assert_eq!(permits, 2);
        }
        r.submit_command(peer, NodeCommand::Cordon).unwrap();
        assert_eq!(ready(&r), 0);
        r.submit_command(head, NodeCommand::Cordon).unwrap();
        r.submit_command(head, NodeCommand::Resume).unwrap();
        assert_eq!(ready(&r), 0);
        r.submit_command(peer, NodeCommand::Resume).unwrap();
        assert_eq!(ready(&r), 1);
        let other = r
            .on_node_hello(hello("other", 3), None, None)
            .unwrap()
            .node_id;
        r.on_node_down(peer);
        assert_eq!(ready(&r), 0);
        assert!(r.execution_group(replica).is_none());
        assert_eq!(
            r.cluster().node(head).unwrap().lifecycle,
            NodeLifecycle::Failed
        );
        assert_eq!(
            r.cluster().node(other).unwrap().lifecycle,
            NodeLifecycle::Stopped
        );
        assert_eq!(r.retired_nodes().len(), 2);
    }
}

#[test]
fn malformed_or_incomplete_batch_never_publishes_a_partial_reservation() {
    let mut r = Router::new(defaults::default_policy(), RouterConfig::default());
    let a = r.on_node_hello(hello("a", 1), None, None).unwrap().node_id;
    let b = r.on_node_hello(hello("b", 2), None, None).unwrap().node_id;
    let valid = batch([r.cluster().node(a).unwrap(), r.cluster().node(b).unwrap()]);
    for case in 0..6 {
        let mut bad = valid.clone();
        match case {
            0 => {
                bad.pop();
            }
            1 => bad[1].1.replicas[0].execution.member = 0,
            2 => bad[1].1.replicas[0].execution.group.epoch += 1,
            3 => {
                for (_, a) in &mut bad {
                    a.replicas[0].execution.group.members[1].devices[0] = "gpu-1".into();
                }
            }
            4 => {
                for (_, a) in &mut bad {
                    a.replicas[0].execution.group.members[0].incarnation = IncarnationId(77);
                }
            }
            _ => bad[1].1.replicas[0].tier = Some(TierId::new("other")),
        }
        assert!(r.assign_batch(bad).is_err());
        assert!(
            r.cluster()
                .all_nodes()
                .all(|n| n.can_change_assignment() && n.assignment_generation == 0)
        );
        assert!(r.take_actions().is_empty());
    }
    r.assign_batch(valid.clone()).unwrap();
    assert!(r.assign_batch(valid).is_err());
    let mut old = register(&r, b, vec![]);
    old.assignment_generation = 0;
    assert!(r.register_node(old, None, None).is_err());
    assert!(
        r.cluster()
            .all_nodes()
            .all(|n| n.lifecycle == NodeLifecycle::Starting)
    );
    assert!(
        r.register_node(register(&r, b, vec![native()]), None, None)
            .is_err()
    );
    assert!(
        r.cluster()
            .all_nodes()
            .all(|n| n.lifecycle == NodeLifecycle::Failed)
    );
}

#[test]
fn restart_waits_for_both_stop_barriers_and_discards_old_acks() {
    let (mut r, a, b) = start();
    r.register_node(register(&r, b, vec![]), None, None)
        .unwrap();
    r.register_node(register(&r, a, vec![managed()]), None, None)
        .unwrap();
    let old_epoch = r
        .cluster()
        .node(a)
        .unwrap()
        .assignment
        .as_ref()
        .unwrap()
        .replicas[0]
        .execution
        .group
        .epoch;
    let old = register(&r, b, vec![]);
    let cmd = NodeCommand::Drain(DrainSpec {
        target: DrainTarget::Restart,
        cache: CacheDisposition::Discard,
        ..Default::default()
    });
    let op = r.submit_command(b, cmd.clone()).unwrap();
    r.cancel_operation(op).unwrap();
    assert_eq!(r.cluster_info().routes.len(), 1);
    r.take_actions();
    let op = r.submit_command(b, cmd).unwrap();
    let mut barriers: Vec<_> = r
        .take_actions()
        .into_iter()
        .filter_map(|a| match a {
            RouterAction::PrepareStop { msg, .. } => Some(msg),
            _ => None,
        })
        .collect();
    assert_eq!(barriers.len(), 2);
    r.on_stop_ready(barriers.pop().unwrap());
    assert!(r.take_actions().is_empty());
    r.on_stop_ready(barriers.pop().unwrap());
    let mut stops: Vec<_> = r
        .take_actions()
        .into_iter()
        .filter_map(|a| match a {
            RouterAction::StopWorkload { msg, .. } => Some(WorkloadStoppedMsg {
                node_id: msg.node_id,
                incarnation: msg.incarnation,
                generation: msg.generation,
            }),
            _ => None,
        })
        .collect();
    assert_eq!(stops.len(), 2);
    r.on_workload_stopped(stops.pop().unwrap(), None);
    assert!(r.take_actions().is_empty());
    let stale = stops.pop().unwrap();
    r.on_workload_stopped(stale.clone(), None);
    assert_eq!(
        r.take_actions()
            .iter()
            .filter(|a| matches!(a, RouterAction::AssignNodeSpec { .. }))
            .count(),
        2
    );
    r.on_workload_stopped(stale, None);
    assert!(r.register_node(old, None, None).is_err());
    r.register_node(register(&r, a, vec![managed()]), None, None)
        .unwrap();
    assert_eq!(r.operation(op).unwrap().state, OperationState::Running);
    assert_eq!(r.cluster_info().routes.len(), 0);
    r.register_node(register(&r, b, vec![]), None, None)
        .unwrap();
    assert_eq!(r.operation(op).unwrap().state, OperationState::Succeeded);
    assert_eq!(r.cluster_info().routes.len(), 1);
    assert!(r.cluster().all_nodes().all(|n| {
        n.assignment_generation == 2
            && n.assignment.as_ref().unwrap().replicas[0]
                .execution
                .group
                .epoch
                == old_epoch + 1
    }));
}

#[test]
fn startup_timeout_withdraws_the_prepared_coordinator_and_fences_a_late_registration() {
    let mut r =
        Router::new(defaults::default_policy(), RouterConfig::default()).with_node_assigner(Pair);
    r.set_startup_timeout(Duration::ZERO);
    let a = r
        .on_node_hello(hello("head", 1), None, None)
        .unwrap()
        .node_id;
    let b = r
        .on_node_hello(hello("member", 2), None, None)
        .unwrap()
        .node_id;
    let delayed = register(&r, b, vec![]);
    let receipt = r
        .register_node(register(&r, a, vec![native()]), None, None)
        .unwrap();
    let replica = receipt.replicas[0].replica_id;
    assert_eq!(r.available_permits(replica), Some(0));
    r.step();
    assert!(
        r.cluster()
            .all_nodes()
            .all(|n| n.lifecycle == NodeLifecycle::Failed)
    );
    assert!(r.register_node(delayed, None, None).is_err());
    assert_eq!(r.available_permits(replica), None);
}

#[test]
fn standby_is_not_a_spare_and_operator_start_prepares_the_batch() {
    let mut r =
        Router::new(defaults::default_policy(), RouterConfig::default()).with_node_assigner(Pair);
    let mut standby = hello("head", 1);
    standby.await_controller = true;
    r.on_node_hello(standby, None, None).unwrap();
    let b = r
        .on_node_hello(hello("member", 2), None, None)
        .unwrap()
        .node_id;
    assert!(r.cluster().all_nodes().all(|n| n.can_change_assignment()));
    assert!(r.take_actions().is_empty());
    r.submit_command(b, NodeCommand::Start(None)).unwrap();
    assert!(
        r.cluster()
            .all_nodes()
            .all(|n| n.lifecycle == NodeLifecycle::Starting)
    );
    assert_eq!(
        r.take_actions()
            .iter()
            .filter(|a| matches!(a, RouterAction::AssignNodeSpec { .. }))
            .count(),
        2
    );
    r.on_workload_stopped(
        WorkloadStoppedMsg {
            node_id: b,
            incarnation: IncarnationId(2),
            generation: 1,
        },
        None,
    );
    assert!(
        r.cluster()
            .all_nodes()
            .all(|n| n.lifecycle == NodeLifecycle::Failed)
    );
    assert!(r.operations().all(|op| op.state == OperationState::Failed));
}

#[test]
fn group_drain_timeout_restores_every_member_before_stop() {
    let (mut r, a, b) = start();
    r.register_node(register(&r, a, vec![managed()]), None, None)
        .unwrap();
    r.register_node(register(&r, b, vec![]), None, None)
        .unwrap();
    let op = r
        .submit_command(
            a,
            NodeCommand::Drain(DrainSpec {
                timeout_ms: Some(0),
                on_timeout: keel_router::TimeoutAction::Abort,
                cache: CacheDisposition::Discard,
                ..Default::default()
            }),
        )
        .unwrap();
    assert_eq!(r.operation(op).unwrap().state, OperationState::TimedOut);
    assert!(
        r.cluster()
            .all_nodes()
            .all(|n| n.lifecycle == NodeLifecycle::Active)
    );
    assert_eq!(r.cluster_info().routes.len(), 1);
    assert!(
        !r.take_actions()
            .iter()
            .any(|a| matches!(a, RouterAction::StopWorkload { .. }))
    );
}

#[path = "connector.rs"]
mod connector;

#[test]
fn mixed_schedulers_compare_eligible_paths_before_reserving_a_permit() {
    let mut r = Router::new(defaults::default_policy(), RouterConfig::default());
    let mut add = |name, reg| {
        r.register_node(register_req(name, None, vec![], vec![reg]), None, None)
            .unwrap()
            .replicas[0]
            .replica_id
    };
    let private = add("private", native());
    let _managed = add("steps", managed());
    assert_eq!(r.available_permits(private), Some(2));
    for id in [1, 2] {
        assert!(
            r.submit_job(make_job(id, "model", vec![1], vec![]))
                .accepted
        );
    }
    // Equal empty paths favor immediate dispatch. The occupied native path
    // must subsequently compete with the idle managed workspace.
    assert_eq!(r.available_permits(private), Some(1));
    assert_eq!(r.prefill_queue_len(), 1);
}

#[test]
fn full_pause_freezes_follower_shards_in_the_coordinators_workspace() {
    use keel_router::{PartWire, PauseScope, RegionExport};
    let (mut r, head, peer) = start();
    r.register_node(register(&r, peer, vec![]), None, None)
        .unwrap();
    let ReplicaRegistration::Managed(mut spec) = managed() else {
        unreachable!()
    };
    spec.capabilities.kv_kinds[0].ranks[0].rank = 1;
    spec.exports.push(RegionExport {
        mapping_generation: 0,
        incarnation: 2,
        generation: 1,
        region: RegionId(0),
        node: peer,
        kind: KindId(0),
        rank: 1,
        slots: 32,
        parts: vec![PartWire {
            base: 0,
            stride: 1024,
            len: 1024,
        }],
        sharding: spec.capabilities.sharding(KindId(0)).encode(),
        transport_desc: vec![1],
    });
    let reg = r
        .register_node(
            register(&r, head, vec![ReplicaRegistration::Managed(spec)]),
            None,
            None,
        )
        .unwrap();
    let region = r
        .cluster()
        .replica(reg.replicas[0].replica_id)
        .unwrap()
        .workspace_regions[0];
    assert!(r.cluster().can_transfer(region, region));
    let reply = r.manage(ManagementReq {
        method: "GET".into(),
        path: "/admin/v1/nodes/member/dependencies".into(),
        body: String::new(),
    });
    let metadata: serde_json::Value = serde_json::from_str(&reply.body).unwrap();
    assert_eq!(metadata["regions"], serde_json::json!([region.0]));
    let op = r
        .submit_command(
            peer,
            NodeCommand::Pause(
                PauseScope::All,
                DrainSpec {
                    target: DrainTarget::Paused,
                    cache: CacheDisposition::Retain,
                    ..Default::default()
                },
            ),
        )
        .unwrap();
    r.step();
    assert!(!r.cluster().can_transfer(region, region));
    r.cancel_operation(op).unwrap();
    assert!(r.cluster().can_transfer(region, region));
}

#[test]
fn agent_exit_supersedes_group_maintenance_and_cannot_be_cancelled() {
    use keel_router::wire::{DRAIN_REQUEST, DrainRequestMsg};
    use keel_router::{PauseScope, TimeoutAction};
    for group in [true, false] {
        let (mut r, head, peer) = start();
        let link = Link::new(LinkConfig {
            name: "follow-exit".into(),
            ..Default::default()
        })
        .unwrap();
        let router = link.endpoint("router", Default::default()).unwrap();
        let leader = link.endpoint("leader", Default::default()).unwrap();
        let member = link.endpoint("member", Default::default()).unwrap();
        for (id, addr, regs) in [
            (head, leader.addr(), vec![managed()]),
            (peer, member.addr(), vec![]),
        ] {
            r.register_node(
                register(&r, id, regs),
                Some(keel_link::Peer::LOCAL),
                Some(addr),
            )
            .unwrap();
        }
        let mut endpoint = RouterEndpoint::new(r, link.clone(), router);
        let command = if group {
            NodeCommand::Drain(DrainSpec {
                target: DrainTarget::Restart,
                cache: CacheDisposition::Discard,
                timeout_ms: Some(60_000),
                on_timeout: TimeoutAction::Abort,
                ..Default::default()
            })
        } else {
            NodeCommand::Pause(
                PauseScope::All,
                DrainSpec {
                    target: DrainTarget::Paused,
                    cache: CacheDisposition::Retain,
                    ..Default::default()
                },
            )
        };
        let initial = endpoint.router_mut().submit_command(head, command).unwrap();
        let send = |ep: &keel_link::Endpoint, n, inc, ms| {
            ep.send(
                endpoint.endpoint().addr(),
                &DRAIN_REQUEST,
                DrainRequestMsg {
                    node_id: n,
                    incarnation: IncarnationId(inc),
                    generation: 1,
                    timeout_ms: ms,
                },
                SendOpts::default(),
            )
            .unwrap();
        };
        send(&member, peer, 2, 5000);
        send(&leader, head, 1, 40);
        send(&member, peer, 2, 5000);
        endpoint.poll();
        let r = endpoint.router_mut();
        for node in [peer, head] {
            let id = r
                .current_operation(node)
                .expect("group exit must include every member");
            assert!(
                r.cancel_operation(id).is_err(),
                "a requested exit cannot be undone"
            );
            assert!(r.submit_command(node, NodeCommand::Resume).is_err());
        }
        let deadline = std::time::Instant::now() + Duration::from_secs(1);
        while endpoint
            .router()
            .cluster()
            .all_nodes()
            .any(|n| n.lifecycle != NodeLifecycle::Stopping)
        {
            assert!(
                std::time::Instant::now() < deadline,
                "group did not honor the earliest agent exit"
            );
            std::thread::sleep(Duration::from_millis(2));
            endpoint.poll();
        }
        let r = endpoint.router_mut();
        for (node_id, inc) in [(head, 1), (peer, 2)] {
            r.on_workload_stopped(
                WorkloadStoppedMsg {
                    node_id,
                    incarnation: IncarnationId(inc),
                    generation: 1,
                },
                None,
            );
        }
        assert_eq!(r.cluster().all_nodes().count(), 0);
        assert_eq!(
            r.operation(initial).unwrap().state,
            OperationState::Cancelled
        );
    }
}
