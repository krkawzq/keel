//! Receipt-aware handoff tests exercise the state machine independently of Link ordering.
use super::*;
use crate::policy::defaults::{DefaultRouterPolicy, default_policy};
use crate::wire::{ManagedRegistration, ReplicaRegistration};
use keel_engine_protocol::TransferId;

pub(super) mod fixtures {
    use crate as keel_router;
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/mod.rs"
    ));
}

type TestRouter = Router<DefaultRouterPolicy>;
const ID: ReqId = ReqId(99);

pub(super) fn register(
    router: &mut Router<impl RouterPolicy>,
    name: &str,
    role: ReplicaRole,
) -> ReplicaId {
    let reg = ReplicaRegistration::Managed(ManagedRegistration {
        base_slots_per_kind: vec![],
        active_slots_per_kind: vec![],
        receipt: None,
        role,
        tier: role.can_decode().then(|| TierId::new("fast")),
        ep_name: name.into(),
        capabilities: fixtures::test_caps("model", 4),
        slots_per_kind: vec![32],
        exports: vec![],
    });
    router
        .register_node(
            fixtures::register_req(name, None, vec![], vec![reg]),
            None,
            None,
        )
        .unwrap()
        .replicas[0]
        .replica_id
}

#[test]
fn queued_prefill_uses_current_mapping_after_extent_publication() {
    for omitted in [false, true] {
        let mut router = Router::new(default_policy(), RouterConfig::default());
        let p = register(&mut router, "p", ReplicaRole::Prefill);
        let d = register(&mut router, "d", ReplicaRole::Decode);
        let target = router.cluster.replica(p).unwrap().node_id;
        let decoder = router.cluster.replica(d).unwrap();
        let owner = decoder.node_id;
        let region = decoder.workspace_regions[0];
        let query = crate::wire::KvExtentQuery {
            node_id: owner,
            incarnation: router.cluster.node(owner).unwrap().incarnation,
            replica_id: d,
            replica_epoch: decoder.replica_epoch,
            role_generation: decoder.role_generation,
            mapping_gen: 3,
        };
        router
            .cache
            .install_extents(&[region], &[32], &[16], &[16], false)
            .unwrap();
        let mut export = RegionExport {
            mapping_generation: 1,
            incarnation: query.incarnation.0,
            generation: 1,
            region,
            node: owner,
            kind: KindId(0),
            rank: 0,
            slots: 32,
            parts: vec![crate::PartWire {
                base: 0,
                stride: 1024,
                len: 1024,
            }],
            sharding: vec![],
            transport_desc: vec![1],
        };
        router
            .cluster
            .set_region_exports(region, vec![export.clone()]);
        assert!(
            router
                .submit_job(fixtures::make_job(ID.0, "model", vec![1; 17], vec![17]))
                .accepted
        );
        router.step();
        // A queued base read can cross a mapping change even with no tail readers.
        let RouterAction::RunPrefill { cmd, .. } = &mut router.actions[0] else {
            panic!()
        };
        cmd.loads.push(SlotCopy {
            kind: KindId(0),
            anchor: LogicalAnchor::Page { index: 0 },
            src_node: owner,
            src: SlotRef {
                region,
                index: 0,
                span: None,
            },
            dst: cmd.page_tables[0].1[0],
        });
        if omitted {
            router
                .node_known_regions
                .entry(target)
                .or_default()
                .insert(region);
        } else {
            cmd.region_exports.push(export.clone());
        }
        router.extent_reservations.insert(d, query);
        export.mapping_generation = query.mapping_gen;
        export.transport_desc = vec![3];
        let update = crate::wire::KvExtentExpanded {
            node_id: owner,
            incarnation: query.incarnation,
            replica_id: d,
            replica_epoch: query.replica_epoch,
            role_generation: query.role_generation,
            mapping_gen: query.mapping_gen,
            active_slots_per_kind: vec![32],
            updated_region_exports: vec![export.clone()],
        };
        let cmd = if omitted {
            let link = keel_link::Link::new(Default::default()).unwrap();
            let ep = link.endpoint("router", Default::default()).unwrap();
            let mut node = link.endpoint("p", Default::default()).unwrap();
            router.cluster.node_mut(target).unwrap().control_addr = Some(node.addr());
            let mut svc = RouterEndpoint::new(router, link.clone(), ep);
            assert!(svc.flush_actions(0, &mut || false));
            let blocked = svc.outbox.pending.pop_front().unwrap();
            svc.outbox.deferred.push_back(blocked);
            svc.outbox.retry_ready = true;
            svc.router.on_kv_extent_expanded(&update);
            svc.flush_actions(1, &mut || false);
            link.poll();
            let Some(Incoming::Message(msg)) = node.poll() else {
                panic!()
            };
            router = svc.router;
            msg.take(&RUN_PREFILL).unwrap()
        } else {
            router.on_kv_extent_expanded(&update);
            let RouterAction::RunPrefill { cmd, .. } = router.take_actions().remove(0) else {
                panic!()
            };
            cmd
        };
        assert_eq!(cmd.region_exports, [export]);
        assert_eq!(cmd.peer_addrs.len(), 1);
        assert!(router.node_known_regions[&target].contains(&region));
    }
}

#[test]
fn handoff_commands_round_trip_grants() {
    let (mut prepare, mut bind) = binding_commands().1;
    for kinds in [vec![], vec![KindId(0)]] {
        prepare.striped_kinds = kinds;
        bind.striped_kinds = prepare.striped_kinds.clone();
        let p2 = postcard::to_stdvec(&prepare).unwrap();
        let b2 = postcard::to_stdvec(&bind).unwrap();

        let restored: PrepareDecodeCmd = postcard::from_bytes(&p2).unwrap();
        assert_eq!(restored.striped_kinds, bind.striped_kinds);
        assert_eq!(
            postcard::from_bytes::<BindDecodeTargetCmd>(&b2).unwrap(),
            bind
        );
    }
}

fn binding_commands() -> (TestRouter, (PrepareDecodeCmd, BindDecodeTargetCmd)) {
    let (r, _, prepare, bind) = binding_with_prompt();
    (r, (prepare, bind))
}

fn binding_with_prompt() -> (
    TestRouter,
    RunPrefillCmd,
    PrepareDecodeCmd,
    BindDecodeTargetCmd,
) {
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let p = register(&mut router, "p", ReplicaRole::Prefill);
    let d = register(&mut router, "d", ReplicaRole::Decode);
    assert!(
        router
            .submit_job(fixtures::make_job(ID.0, "model", vec![1; 17], vec![17]))
            .accepted
    );
    router.step();
    let RouterAction::RunPrefill { cmd, .. } = router.take_actions().remove(0) else {
        panic!()
    };
    router.on_prefill_lead_trigger(PrefillLeadTriggerMsg {
        req_id: ID,
        replica_id: p,
        prefill_lease: cmd.lease,
        computed_tokens: 0,
        remaining_tokens: 17,
        ready_full_pages: 0,
        remaining_steps_est: 1,
    });
    let mut actions = router.take_actions().into_iter();
    let Some(RouterAction::PrepareDecode { cmd: prepare, .. }) = actions.next() else {
        panic!()
    };
    let Some(RouterAction::BindDecodeTarget { cmd: bind, .. }) = actions.next() else {
        panic!()
    };
    assert_eq!(bind.decode_replica, d);
    (router, cmd, prepare, bind)
}

pub(super) fn bound() -> (TestRouter, PrefillHandoffSentMsg, ReplicaId) {
    let (mut router, (prepare, cmd)) = binding_commands();
    let d = prepare.replica_id;
    let Some(RequestState::Prefill(s)) = router.active.get_mut(&ID) else {
        panic!()
    };
    // Select a decoder that reports its activation manifest.
    s.binding.as_mut().unwrap().require_receipt = true;
    let sent = PrefillHandoffSentMsg {
        req_id: ID,
        prefill_lease: cmd.prefill_lease,
        decode_lease: prepare.lease,
        sealed: vec![],
        sealed_pages: 0,
        ok: true,
        error: None,
        relay_commit: None,
        manifest: [4; 32],
    };
    (router, sent, d)
}

fn assert_retired(router: &TestRouter, sent: &PrefillHandoffSentMsg) {
    assert!(!router.contains_request(ID));
    assert_eq!(router.cache().lease_depth(sent.prefill_lease), None);
    assert_eq!(router.cache().lease_depth(sent.decode_lease), None);
}

#[test]
fn fabric_warmup_is_session_bound_and_does_not_publish_capacity() {
    use crate::wire::{FABRIC_LISTENING, PRECONNECT_FABRIC};
    use keel_link::{EndpointOpts, Link, LinkConfig};

    let link = Link::new(LinkConfig {
        name: "warmup".into(),
        ..Default::default()
    })
    .unwrap();
    let endpoint = link.endpoint("router", EndpointOpts::default()).unwrap();
    let addr = endpoint.addr();
    let mut active = link.endpoint("p", EndpointOpts::default()).unwrap();
    let joining = link.endpoint("d", EndpointOpts::default()).unwrap();
    let mut router = Router::new(default_policy(), RouterConfig::default())
        .with_node_assigner(|_: &NodeState, _: &ClusterState| Some(NodeAssignment::default()));
    let replica = register(&mut router, "p", ReplicaRole::Prefill);
    let pid = router.cluster.replica(replica).unwrap().node_id;
    let peer = router.cluster.node_mut(pid).unwrap();
    peer.control_addr = Some(active.addr());
    let target = (pid, peer.incarnation, peer.assignment_generation);
    let hello = NodeHelloReq {
        node_name: "d".into(),
        proc_name: "incoming".into(),
        control_ep: "d".into(),
        link_addr: None,
        transport_peer_addr: "127.0.0.1:19221".into(),
        incarnation: IncarnationId(51),
        labels: Default::default(),
        role_hint: None,
        inventory: Default::default(),
        await_controller: false,
    };
    let id = router
        .on_node_hello(hello, None, Some(joining.addr()))
        .unwrap()
        .node_id;
    let mut service = RouterEndpoint::new(router, link.clone(), endpoint);
    let announce = |ep: &Endpoint, generation| {
        ep.send(
            addr,
            &FABRIC_LISTENING,
            (id, IncarnationId(51), generation),
            SendOpts::default(),
        )
        .unwrap();
    };
    announce(&active, 1);
    announce(&joining, 2);
    service.poll();
    assert!(active.poll().is_none());
    announce(&joining, 1);
    announce(&joining, 1);
    service.poll();
    let Some(Incoming::Message(msg)) = active.poll() else {
        panic!("missing warmup")
    };
    let (node, incarnation, generation, remote) = msg.take(&PRECONNECT_FABRIC).unwrap();
    assert_eq!((node, incarnation, generation), target);
    assert_eq!(remote.to_string(), "127.0.0.1:19221");
    assert!(active.poll().is_none());
    assert!(!service.router.cluster.node(id).unwrap().healthy);
}

#[test]
fn declined_activation_retries_only_after_both_handoff_receipts() {
    for producer_first in [false, true] {
        let (mut r, sent, d) = bound();
        let owner = r.cluster.replica(d).unwrap().node_id;
        assert_eq!(r.preparation_owner(ID, sent.decode_lease), Some(owner));
        assert_eq!(r.preparation_owner(ID, sent.prefill_lease), None);
        if producer_first {
            r.on_prefill_handoff_sent(sent.clone());
        } else {
            r.on_preparation_cancelled(ID, sent.decode_lease);
        }
        assert_eq!(r.prefill_queue_len(), 0);
        assert!(r.cache().lease_depth(sent.decode_lease).is_some());
        if producer_first {
            r.on_preparation_cancelled(ID, sent.decode_lease);
        } else {
            r.on_prefill_handoff_sent(sent.clone());
        }
        assert_eq!(r.prefill_queue_len(), 1);
        assert!(r.cache().lease_depth(sent.decode_lease).is_none());
        assert!(r.cache().lease_depth(sent.prefill_lease).is_none());
        r.on_preparation_cancelled(ID, sent.decode_lease);
        r.on_prefill_handoff_sent(sent.clone());
        r.step();
        assert!(matches!(&r.take_actions()[..],
            [RouterAction::RunPrefill {cmd, ..}] if cmd.lease != sent.prefill_lease));
    }
}

#[test]
fn early_decline_preserves_producer_fence_on_client_cancel() {
    let (mut r, sent, _) = bound();
    r.on_preparation_cancelled(ID, sent.decode_lease);
    r.cancel_job(ID);
    assert!(r.cache().lease_depth(sent.decode_lease).is_some());
    r.on_prefill_handoff_sent(sent.clone());
    assert_retired(&r, &sent);
    assert_eq!(r.prefill_queue_len(), 0);
}

#[test]
fn activation_after_decline_requires_the_decoder_to_fence_execution() {
    let (mut r, sent, d) = bound();
    r.on_preparation_cancelled(ID, sent.decode_lease);
    r.activated(d, ID, TransferId(sent.decode_lease.0), sent.manifest);
    r.on_prefill_handoff_sent(sent.clone());
    assert!(r.cache().lease_depth(sent.decode_lease).is_some());
    assert_eq!(r.prefill_queue_len(), 0);
    r.on_finish_lease(finish(sent.decode_lease));
    assert_retired(&r, &sent);
}

#[test]
fn decline_cannot_replay_an_activated_decoder_or_exceed_budget() {
    let (mut r, sent, d) = bound();
    r.activated(d, ID, TransferId(sent.decode_lease.0), sent.manifest);
    r.on_preparation_cancelled(ID, sent.decode_lease);
    r.on_prefill_handoff_sent(sent.clone());
    assert!(matches!(
        r.active.get(&ID),
        Some(RequestState::Generation(_))
    ));
    r.on_finish_lease(finish(sent.decode_lease));
    assert_retired(&r, &sent);

    let (mut r, sent, _) = bound();
    r.config.max_prefill_retries = 0;
    r.on_preparation_cancelled(ID, sent.decode_lease);
    r.on_prefill_handoff_sent(sent.clone());
    assert_retired(&r, &sent);
    assert!(matches!(
        &r.take_actions()[..],
        [RouterAction::JobFailed { .. }]
    ));
}

#[test]
fn target_import_retry_waits_for_the_exact_decoder_cancellation() {
    let (mut r, mut sent, _) = bound();
    sent.ok = false;
    sent.error = Some(format!(
        "{}peer timeout",
        crate::wire::HANDOFF_IMPORT_FAILED
    ));
    r.on_prefill_handoff_sent(sent.clone());
    assert_eq!(r.prefill_queue_len(), 1);
    assert_eq!(r.cache().lease_depth(sent.prefill_lease), None);
    assert!(r.cache().lease_depth(sent.decode_lease).is_some());
    r.on_preparation_cancelled(ID, sent.prefill_lease);
    r.step();
    let actions = r.take_actions();
    assert!(
        actions
            .iter()
            .any(|a| matches!(a, RouterAction::CancelOnNode { .. }))
    );
    assert!(!actions.iter().any(|a| matches!(
        a,
        RouterAction::RunPrefill { .. } | RouterAction::JobFailed { .. }
    )));
    r.on_preparation_cancelled(ID, sent.decode_lease);
    r.step();
    assert!(r.take_actions().iter().any(
        |a| matches!(a, RouterAction::RunPrefill { cmd, .. } if cmd.lease != sent.prefill_lease)
    ));
    assert_eq!(r.prefill_queue_len(), 0);
}

#[test]
fn target_import_failure_never_replays_a_terminal_or_activated_decode() {
    for activated in [true, false] {
        let (mut r, mut sent, d) = bound();
        sent.ok = false;
        sent.error = Some(format!("{}unavailable", crate::wire::HANDOFF_IMPORT_FAILED));
        if activated {
            r.activated(d, ID, TransferId(sent.decode_lease.0), sent.manifest);
            r.on_prefill_handoff_sent(sent.clone());
        } else {
            r.on_prefill_handoff_sent(sent.clone());
            r.on_finish_lease(finish(sent.decode_lease));
        }
        r.step();
        assert_eq!(r.prefill_queue_len(), 0);
        assert!(
            !r.take_actions()
                .iter()
                .any(|a| matches!(a, RouterAction::RunPrefill { .. }))
        );
    }
}

#[test]
fn target_import_retry_respects_prefill_budget() {
    let (mut r, mut sent, _) = bound();
    r.config.max_prefill_retries = 0;
    sent.ok = false;
    sent.error = Some(format!(
        "{}peer timeout",
        crate::wire::HANDOFF_IMPORT_FAILED
    ));
    r.on_prefill_handoff_sent(sent.clone());
    assert_eq!(r.prefill_queue_len(), 0);
    assert!(
        r.take_actions()
            .iter()
            .any(|a| matches!(a, RouterAction::JobFailed { .. }))
    );
    r.on_preparation_cancelled(ID, sent.decode_lease);
    assert_retired(&r, &sent);
}

#[test]
fn parked_producer_receipt_survives_cancellation() {
    let (mut r, sent, _) = bound();
    r.on_prefill_handoff_sent(sent.clone());
    r.cancel_job(ID);
    r.on_preparation_cancelled(ID, sent.decode_lease);
    assert_retired(&r, &sent);
}

#[test]
fn bad_activation_digest_fails_the_gateway_once() {
    let (mut r, sent, d) = bound();
    let transfer = TransferId(sent.decode_lease.0);
    r.activated(d, ID, transfer, sent.manifest);
    r.activated(d, ID, transfer, [5; 32]);
    r.on_prefill_handoff_sent(sent.clone());
    r.on_preparation_cancelled(ID, sent.decode_lease);
    assert_retired(&r, &sent);
    assert_eq!(
        r.take_actions()
            .iter()
            .filter(|a| matches!(a, RouterAction::JobFailed { .. }))
            .count(),
        1
    );
}

#[test]
fn unrelated_load_source_loss_fences_both_endpoints() {
    let (mut r, sent, _) = bound();
    let other = register(&mut r, "source", ReplicaRole::Prefill);
    let region = r.cluster().replica(other).unwrap().workspace_regions[0];
    let Some(RequestState::Prefill(p)) = r.active.get_mut(&ID) else {
        panic!()
    };
    p.p.load_source_regions.push(region);
    r.on_replica_unhealthy(other, &[region]);
    r.on_preparation_cancelled(ID, sent.decode_lease);
    assert!(r.cache().lease_depth(sent.decode_lease).is_some());
    r.on_prefill_handoff_sent(sent.clone());
    assert_retired(&r, &sent);
}

#[test]
fn completed_load_does_not_cancel_a_live_handoff_when_source_is_lost() {
    let (mut r, sent, d) = bound();
    let other = register(&mut r, "source", ReplicaRole::Prefill);
    let region = r.cluster().replica(other).unwrap().workspace_regions[0];
    let Some(RequestState::Prefill(p)) = r.active.get_mut(&ID) else {
        panic!()
    };
    p.p.load_source_regions.push(region);
    let ticket = TicketId(20);
    p.p.load = Some(ticket);
    assert!(p.p.take_ticket(ticket));
    r.on_replica_unhealthy(other, &[region]);
    assert!(r.take_actions().is_empty());
    r.on_prefill_handoff_sent(sent.clone());
    r.activated(d, ID, TransferId(sent.decode_lease.0), sent.manifest);
    assert!(matches!(
        r.active.get(&ID),
        Some(RequestState::Generation(_))
    ));
}

pub(super) fn finish(lease: LeaseId) -> FinishLeaseMsg {
    FinishLeaseMsg {
        req_id: ID,
        lease,
        outputs: 2,
        output_keys: vec![],
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    }
}

fn relay(sent: &mut PrefillHandoffSentMsg, d: ReplicaId) {
    let commit = HandoffCommitMsg {
        span_lengths: vec![],
        decode_lease: sent.decode_lease,
        req_id: ID,
        replica_id: d,
        first_token: 23,
        first_token_logprob: None,
        sealed_pages: 0,
        prompt_usage: Default::default(),
        ok: true,
        error: None,
    };
    sent.manifest = commit.manifest(sent.prefill_lease);
    sent.relay_commit = Some(commit);
}

#[test]
fn direct_activation_suppresses_relay_and_clears_deadline_in_either_order() {
    for direct_first in [false, true] {
        let (mut r, mut sent, d) = bound();
        relay(&mut sent, d);
        assert!(r.bound_decode_leases.next_deadline().is_none());
        r.expire_handoff_receipts(Instant::now() + Duration::from_secs(3600));
        if direct_first {
            r.activated(d, ID, TransferId(sent.decode_lease.0), sent.manifest);
        }
        r.on_prefill_handoff_sent(sent.clone());
        r.on_prefill_handoff_sent(sent.clone());
        let relays = r
            .take_actions()
            .into_iter()
            .filter(|a| matches!(a, RouterAction::RelayHandoffCommit { .. }))
            .count();
        assert_eq!(relays, usize::from(!direct_first));
        if !direct_first {
            r.activated(d, ID, TransferId(sent.decode_lease.0), sent.manifest);
        }
        assert!(r.bound_decode_leases.next_deadline().is_none());
        r.expire_handoff_receipts(Instant::now() + Duration::from_secs(3600));
        assert!(matches!(
            r.active.get(&ID),
            Some(RequestState::Generation(_))
        ));
        r.on_finish_lease(finish(sent.decode_lease));
        assert_retired(&r, &sent);
    }
}

#[test]
fn receipt_timeout_ends_logical_wait_without_recycling_live_leases() {
    for first in ["producer", "activated", "finished"] {
        let (mut r, sent, d) = bound();
        let report = |r: &mut TestRouter| match first {
            "producer" => r.on_prefill_handoff_sent(sent.clone()),
            "activated" => r.activated(d, ID, TransferId(sent.decode_lease.0), sent.manifest),
            _ => r.on_finish_lease(finish(sent.decode_lease)),
        };
        report(&mut r);
        let deadline = r.bound_decode_leases.next_deadline().unwrap();
        report(&mut r);
        assert_eq!(r.bound_decode_leases.next_deadline(), Some(deadline));
        r.expire_handoff_receipts(deadline - Duration::from_millis(1));
        assert!(r.take_actions().is_empty());
        r.expire_handoff_receipts(deadline);
        assert!(r.bound_decode_leases.next_deadline().is_none());
        assert_eq!(
            r.take_actions()
                .iter()
                .filter(|a| matches!(a, RouterAction::JobFailed { .. }))
                .count(),
            1
        );
        assert!(r.cache().lease_depth(sent.decode_lease).is_some());
        if first != "producer" {
            assert!(r.cache().lease_depth(sent.prefill_lease).is_some());
            r.on_prefill_handoff_sent(sent.clone());
        }
        if first != "finished" {
            r.on_finish_lease(finish(sent.decode_lease));
        }
        assert_retired(&r, &sent);
        r.on_prefill_handoff_sent(sent.clone());
        r.on_finish_lease(finish(sent.decode_lease));
        r.expire_handoff_receipts(deadline);
        assert!(r.take_actions().is_empty());
    }
}

#[test]
fn malformed_relay_fails_instead_of_awaiting_an_impossible_activation() {
    let (mut r, mut sent, d) = bound();
    relay(&mut sent, d);
    sent.manifest = [0; 32];
    r.on_prefill_handoff_sent(sent.clone());
    assert!(
        r.take_actions()
            .iter()
            .any(|a| matches!(a, RouterAction::JobFailed { .. }))
    );
    assert!(r.cache().lease_depth(sent.prefill_lease).is_none());
    r.on_preparation_cancelled(ID, sent.decode_lease);
    assert_retired(&r, &sent);
}

#[test]
fn decoder_failure_does_not_free_a_push_destination_or_replay() {
    let (mut r, sent, d) = bound();
    register(&mut r, "spare", ReplicaRole::Prefill);
    r.on_replica_unhealthy(d, &[]);
    assert_eq!(r.prefill_queue_len(), 0);
    assert!(r.cache().lease_depth(sent.decode_lease).is_some());
    r.on_prefill_handoff_sent(sent.clone());
    assert_retired(&r, &sent);
}

#[test]
fn unsent_hybrid_retry_needs_no_cancel_receipt() {
    let mut r = Router::new(default_policy(), RouterConfig::default());
    register(&mut r, "h", ReplicaRole::Hybrid);
    assert!(
        r.submit_job(fixtures::make_job(ID.0, "model", vec![1; 17], vec![17]))
            .accepted
    );
    r.step();
    let src = register(&mut r, "source", ReplicaRole::Prefill);
    let region = r.cluster().replica(src).unwrap().workspace_regions[0];
    let Some(RequestState::Generation(g)) = r.active.get_mut(&ID) else {
        panic!()
    };
    g.d.load_source_regions.push(region);
    let lease = g.d.lease;
    r.on_replica_unhealthy(src, &[region]);
    assert!(r.cache().lease_depth(lease).is_none());
    assert!(!r.retiring.contains_key(&ID));
    assert!(r.take_actions().is_empty());
}

#[test]
fn relay_still_queued_when_direct_activation_arrives_is_harmless() {
    let (mut r, mut sent, d) = bound();
    relay(&mut sent, d);
    r.on_prefill_handoff_sent(sent.clone());
    assert!(
        r.actions
            .iter()
            .any(|a| matches!(a, RouterAction::RelayHandoffCommit { .. }))
    );
    r.activated(d, ID, TransferId(sent.decode_lease.0), sent.manifest);
    assert!(r.take_actions().is_empty());
    assert!(matches!(
        r.active.get(&ID),
        Some(RequestState::Generation(_))
    ));
    r.on_finish_lease(finish(sent.decode_lease));
    assert_retired(&r, &sent);
}

#[test]
fn failed_decoder_finish_after_producer_report_is_already_fenced() {
    let (mut r, sent, d) = bound();
    let decoder = r.cluster.replica(d).unwrap().node_id;
    let other = register(&mut r, "prefix-owner", ReplicaRole::Decode);
    let prefix = r.cluster.replica(other).unwrap().workspace_regions[0];
    r.node_known_regions
        .entry(decoder)
        .or_default()
        .insert(prefix);
    r.on_prefill_handoff_sent(sent.clone());
    r.on_finish_lease(FinishLeaseMsg {
        error: Some("import remote regions failed: timeout".into()),
        ..finish(sent.decode_lease)
    });
    assert!(!r.node_known_regions.contains_key(&decoder));
    assert_retired(&r, &sent);
    r.node_known_regions
        .entry(decoder)
        .or_default()
        .insert(prefix);
    r.on_finish_lease(FinishLeaseMsg {
        error: Some("import remote regions failed: timeout".into()),
        ..finish(sent.decode_lease)
    });
    assert!(r.node_known_regions[&decoder].contains(&prefix));
    assert!(matches!(
        &r.take_actions()[..],
        [RouterAction::JobFailed { .. }]
    ));
}

pub(super) fn pulling() -> (TestRouter, ReplicaId, LeaseId, StartDecodeCmd) {
    let mut r = Router::new(default_policy(), RouterConfig::default());
    let p = register(&mut r, "p", ReplicaRole::Prefill);
    register(&mut r, "d", ReplicaRole::Decode);
    assert!(
        r.submit_job(fixtures::make_job(ID.0, "model", vec![1; 17], vec![17]))
            .accepted
    );
    r.step();
    let RouterAction::RunPrefill { node_id, cmd } = r.take_actions().remove(0) else {
        panic!()
    };
    r.on_prefill_done(PrefillDoneMsg {
        handoff: crate::HandoffDesc {
            req_id: ID,
            prefill_node: node_id,
            prefill_replica: p,
            prefill_lease: cmd.lease,
            first_token: 1,
            first_token_logprob: None,
            sealed_pages: 1,
            tail_pages: vec![(keel_engine_protocol::KindId(0), cmd.page_tables[0].1[1])],
            state_slots: vec![],
            prompt_usage: Default::default(),
        },
        sealed: vec![(PageKey(17), vec![])],
        error: None,
    });
    r.step();
    let RouterAction::StartDecode { cmd: d, .. } = r.take_actions().remove(0) else {
        panic!()
    };
    (r, p, cmd.lease, d)
}

#[test]
fn failed_pull_invalidates_the_readers_region_cache() {
    let (mut r, p, _, d) = pulling();
    let decoder = r.cluster.replica(d.replica_id).unwrap().node_id;
    let source = r.cluster.replica(p).unwrap().workspace_regions[0];
    r.node_known_regions
        .entry(decoder)
        .or_default()
        .insert(source);
    let mut failure = KvLoadedMsg {
        req_id: ID,
        ticket: d.load_ticket,
        handoff: Some(TransferId(d.lease.0 + 1)),
        ok: false,
        error: None,
    };
    r.on_kv_loaded(failure.clone());
    assert!(r.node_known_regions[&decoder].contains(&source));
    failure.handoff = Some(TransferId(d.lease.0));
    r.on_kv_loaded(failure);
    assert!(!r.node_known_regions.contains_key(&decoder));
}

#[test]
fn pull_source_loss_waits_for_the_surviving_reader() {
    let (mut r, p, lease, d) = pulling();
    r.on_replica_unhealthy(p, &[]);
    assert!(r.cache().lease_depth(lease).is_some());
    r.on_kv_loaded(KvLoadedMsg {
        req_id: ID,
        ticket: d.load_ticket,
        handoff: Some(TransferId(d.lease.0)),
        ok: false,
        error: None,
    });
    assert!(r.cache().lease_depth(lease).is_none());
    assert!(r.cache().lease_depth(d.lease).is_some());
    r.on_finish_lease(finish(d.lease));
    assert!(!r.contains_request(ID));
}

fn output_capture(
    r: &mut TestRouter,
    sent: &PrefillHandoffSentMsg,
    d: ReplicaId,
    host: NodeId,
) -> (FrontierWrittenMsg, RegionId) {
    let owner = r.cluster().replica(d).unwrap().node_id;
    let domain = r.cluster().replica(d).unwrap().domain.clone();
    let (_, regions) = r
        .cache_mut()
        .register_frontier_pool(
            &domain,
            host,
            crate::CacheTier::HostPool,
            1,
            4096,
            4096,
            &[keel_engine_protocol::KindId(0)],
        )
        .unwrap();
    let outcome = r
        .on_reserve_frontier(
            owner,
            ReserveFrontierWireReq {
                req_id: ID,
                lease: sent.decode_lease,
                domain: domain.clone(),
                point: keel_pages::FrontierPoint::Output,
                format: 3,
                tp_layout: keel_pages::TpLayout {
                    rank_count: 1,
                    layout_tag: 0,
                },
                position: 18,
                epoch: 0,
                preferred_tier: keel_pages::FrontierRouteTier::HostPool,
                allow_host_pool_fallback: false,
                need_src_state_slot: false,
            },
        )
        .outcome;
    let ReserveFrontierWireOutcome::Reserved(grant) = outcome else {
        panic!("{outcome:?}")
    };
    let fw = FrontierWrittenMsg {
        req_id: ID,
        lease: sent.decode_lease,
        domain,
        reservation: grant.reservation,
        commit: None,
        required_sealed_depth: 1,
        aborted: false,
        writer_fenced: true,
    };
    (fw, regions[0].1)
}

#[test]
fn lost_writer_releases_only_fenced_remote_captures_even_before_seal() {
    use keel_link::{EndpointOpts, Link, LinkConfig};
    for late in [false, true] {
        let (mut r, sent, d) = bound();
        let decoder = r.cluster.replica(d).unwrap().node_id;
        let host = r.producer_node(ID).unwrap();
        let (fw, region) = output_capture(&mut r, &sent, d, host);
        if !late {
            r.on_frontier_written(fw.clone());
        }
        r.on_prefill_handoff_sent(sent.clone());
        r.activated(d, ID, TransferId(sent.decode_lease.0), sent.manifest);
        assert!(r.cache.region_busy(region));
        let link = Link::new(LinkConfig::default()).unwrap();
        let control = link.endpoint("d", EndpointOpts::default()).unwrap();
        let master = link.endpoint("router", EndpointOpts::default()).unwrap();
        let addr = master.addr();
        r.cluster.node_mut(decoder).unwrap().control_addr = Some(control.addr());
        let mut service = RouterEndpoint::new(r, link, master);
        service.router_mut().on_node_down(decoder);
        service.router_mut().take_actions();
        assert_eq!(service.router().cache.region_busy(region), late);
        if late {
            for invalid in [
                FrontierWrittenMsg {
                    writer_fenced: false,
                    ..fw.clone()
                },
                FrontierWrittenMsg {
                    req_id: ReqId(100),
                    ..fw.clone()
                },
            ] {
                control
                    .send(addr, &FRONTIER_WRITTEN, invalid, SendOpts::default())
                    .unwrap();
            }
            service.poll();
            assert!(service.router().cache.region_busy(region));
            control
                .send(addr, &FRONTIER_WRITTEN, fw, SendOpts::default())
                .unwrap();
            service.poll();
        }
        assert!(!service.router().cache.region_busy(region));
        assert_eq!(service.router().unfenced_operations(decoder), 0);
        assert_retired(service.router(), &sent);
    }
}

#[test]
fn decoder_loss_after_finish_keeps_only_the_producers_write_fence() {
    let (mut r, sent, d) = bound();
    let decoder = r.cluster.replica(d).unwrap().node_id;
    let host = r.producer_node(ID).unwrap();
    let (_, region) = output_capture(&mut r, &sent, d, host);
    r.activated(d, ID, TransferId(sent.decode_lease.0), sent.manifest);
    r.on_finish_lease(finish(sent.decode_lease));
    r.on_node_down(decoder);
    assert_eq!(r.unfenced_operations(decoder), 0);
    assert!(r.cache.lease_depth(sent.decode_lease).is_some());
    r.on_prefill_handoff_sent(sent.clone());
    assert!(!r.cache.region_busy(region));
    assert_retired(&r, &sent);
}

fn remote_load() -> (TestRouter, NodeId, RegionId, LeaseId, RunPrefillCmd) {
    let mut r = Router::new(default_policy(), RouterConfig::default());
    let p = register(&mut r, "p", ReplicaRole::Prefill);
    let d = register(&mut r, "d", ReplicaRole::Decode);
    let reader = r.cluster.replica(p).unwrap().node_id;
    let src = r.cluster.replica(d).unwrap();
    let region = src.workspace_regions[0];
    let seed = r
        .cache
        .admit(
            &r.cluster,
            &AdmitParams {
                domain: &src.domain,
                workspace: src.workspace_pool,
                dst_node: src.node_id,
                keys: &[],
                max_use_pages: 0,
                need_boundary: &[],
                total_pages: 1,
                private_slots: &[],
                snapshots: None,
                accounted_pages: 0,
            },
            |_, _| None,
        )
        .unwrap();
    r.cache.seal(seed.lease, PageKey(17), &[]).unwrap();
    r.cache.release(seed.lease).unwrap();
    assert!(
        r.submit_job(fixtures::make_job(ID.0, "model", vec![1; 17], vec![17]))
            .accepted
    );
    r.step();
    let RouterAction::RunPrefill { cmd, .. } = r.take_actions().remove(0) else {
        panic!()
    };
    assert!(cmd.load_ticket.is_some());
    (r, reader, region, seed.lease, cmd)
}

#[test]
fn failed_load_without_handoff_invalidates_only_a_live_ticket() {
    let (mut r, reader, region, _, cmd) = remote_load();
    let failure = KvLoadedMsg {
        req_id: ID,
        ticket: cmd.load_ticket,
        handoff: None,
        ok: false,
        error: None,
    };
    r.node_known_regions
        .entry(reader)
        .or_default()
        .insert(region);
    r.on_kv_loaded(failure.clone());
    assert!(!r.node_known_regions.contains_key(&reader));
    r.node_known_regions
        .entry(reader)
        .or_default()
        .insert(region);
    r.on_kv_loaded(failure);
    assert!(r.node_known_regions[&reader].contains(&region));
}

#[test]
fn terminal_receipt_fences_only_the_retired_attempts_remote_load() {
    use keel_link::{EndpointOpts, Link, LinkConfig};
    let (mut r, reader, region, old_lease, cmd) = remote_load();
    let link = Link::new(LinkConfig::default()).unwrap();
    let control = link.endpoint("p", EndpointOpts::default()).unwrap();
    let master = link.endpoint("router", EndpointOpts::default()).unwrap();
    let addr = master.addr();
    r.cluster.node_mut(reader).unwrap().control_addr = Some(control.addr());
    let mut service = RouterEndpoint::new(r, link, master);
    service.router_mut().on_node_down(reader);
    service.router_mut().take_actions();
    assert!(service.router().cache.region_busy(region));
    control
        .send(addr, &FINISH_LEASE, finish(old_lease), SendOpts::default())
        .unwrap();
    service.poll();
    assert!(service.router().cache.region_busy(region));
    control
        .send(addr, &FINISH_LEASE, finish(cmd.lease), SendOpts::default())
        .unwrap();
    service.poll();
    assert!(!service.router().cache.region_busy(region));
    assert_eq!(service.router().unfenced_operations(reader), 0);
}

#[test]
fn parked_frontier_receipt_can_still_join_later_seals_after_promotion() {
    let (mut r, sent, d) = bound();
    let owner = r.cluster.replica(d).unwrap().node_id;
    let (fw, _) = output_capture(&mut r, &sent, d, owner);
    r.on_frontier_written(fw.clone());
    r.on_frontier_written(fw.clone());
    r.on_prefill_handoff_sent(sent.clone());
    r.activated(d, ID, TransferId(sent.decode_lease.0), sent.manifest);
    let Some(RequestState::Generation(g)) = r.active.get(&ID) else {
        panic!()
    };
    assert_eq!(g.frontier_writes, vec![fw]);
    r.on_finish_lease(finish(sent.decode_lease));
    assert_retired(&r, &sent);
}

#[test]
fn reordered_terminal_reports_complete_and_retire_exactly_once() {
    for sequence in ["PAF", "PFA", "APF", "AFP", "FPA", "FAP"] {
        let (mut r, sent, d) = bound();
        for event in sequence.chars() {
            for _ in 0..2 {
                match event {
                    'P' => r.on_prefill_handoff_sent(sent.clone()),
                    'A' => r.activated(d, ID, TransferId(sent.decode_lease.0), sent.manifest),
                    'F' => r.on_finish_lease(finish(sent.decode_lease)),
                    _ => unreachable!(),
                }
            }
        }
        assert_retired(&r, &sent);
        assert!(r.bound_decode_leases.next_deadline().is_none());
        assert!(r.take_actions().is_empty());
        let usage = &r.admin_cluster_status().cache_usage[0];
        assert_eq!((usage.completed, usage.failed, usage.inflight), (1, 0, 0));
    }
}

#[test]
fn producer_loss_after_receipt_does_not_retain_an_already_finished_push() {
    let (mut r, sent, _) = bound();
    let producer = r.producer_node(ID).unwrap();
    r.on_prefill_handoff_sent(sent.clone());
    r.on_node_down(producer);
    r.on_preparation_cancelled(ID, sent.decode_lease);
    assert_retired(&r, &sent);
    assert_eq!(r.unfenced_operations(producer), 0);
}

#[test]
fn retired_decoder_capture_receipt_can_precede_the_producer() {
    use keel_link::{EndpointOpts, Link, LinkConfig};
    for decoder_first in [true, false] {
        let (mut r, sent, d) = bound();
        let decoder = r.cluster.replica(d).unwrap().node_id;
        r.activated(d, ID, TransferId(sent.decode_lease.0), sent.manifest);
        r.io_fences.track_frontier(sent.decode_lease, decoder, ID);
        let link = Link::new(LinkConfig {
            name: "late-finish".into(),
            ..Default::default()
        })
        .unwrap();
        let control = link.endpoint("d", EndpointOpts::default()).unwrap();
        let master = link.endpoint("router", EndpointOpts::default()).unwrap();
        let addr = master.addr();
        r.cluster.node_mut(decoder).unwrap().control_addr = Some(control.addr());
        let mut service = RouterEndpoint::new(r, link, master);
        service.router_mut().on_node_down(decoder);
        service.router_mut().take_actions();
        if !decoder_first {
            service.router_mut().on_prefill_handoff_sent(sent.clone());
        }
        for wrong in [
            FinishLeaseMsg {
                req_id: ReqId(100),
                ..finish(sent.decode_lease)
            },
            finish(sent.prefill_lease),
        ] {
            control
                .send(addr, &FINISH_LEASE, wrong, SendOpts::default())
                .unwrap();
        }
        service.poll();
        assert_eq!(service.router().unfenced_operations(decoder), 1);
        control
            .send(
                addr,
                &FINISH_LEASE,
                finish(sent.decode_lease),
                SendOpts::default(),
            )
            .unwrap();
        service.poll();
        assert_eq!(service.router().unfenced_operations(decoder), 0);
        if decoder_first {
            assert!(service.router().contains_request(ID));
            service.router_mut().on_prefill_handoff_sent(sent.clone());
        }
        assert_eq!(service.router().unfenced_operations(decoder), 0);
        assert_retired(service.router(), &sent);
    }
}

#[test]
fn retired_detached_done_waits_for_drained_to_settle_checkpoint() {
    use crate::wire::{FRONTIER_PRODUCER, FrontierProducer};
    use keel_link::{EndpointOpts, Link, LinkConfig};
    let (mut r, sent, _) = bound();
    let producer = r.producer_node(ID).unwrap();
    let prefill_replica = r.cluster.node(producer).unwrap().replica_ids[0];
    r.io_fences.track_frontier(sent.prefill_lease, producer, ID);
    let link = Link::new(LinkConfig {
        name: "late-done".into(),
        ..Default::default()
    })
    .unwrap();
    let control = link.endpoint("p", EndpointOpts::default()).unwrap();
    let master = link.endpoint("router", EndpointOpts::default()).unwrap();
    let addr = master.addr();
    r.cluster.node_mut(producer).unwrap().control_addr = Some(control.addr());
    let mut service = RouterEndpoint::new(r, link, master);
    service.router_mut().on_node_down(producer);
    service.router_mut().take_actions();
    service
        .router_mut()
        .on_preparation_cancelled(ID, sent.decode_lease);
    assert_eq!(service.router().unfenced_operations(producer), 2);
    let done = FrontierProducer::Done(PrefillDoneMsg {
        handoff: crate::HandoffDesc {
            req_id: ID,
            prefill_node: producer,
            prefill_replica,
            prefill_lease: sent.prefill_lease,
            first_token: 1,
            first_token_logprob: None,
            sealed_pages: 0,
            tail_pages: vec![],
            state_slots: vec![],
            prompt_usage: Default::default(),
        },
        sealed: vec![],
        error: None,
    });
    control
        .send(addr, &FRONTIER_PRODUCER, done, SendOpts::default())
        .unwrap();
    service.poll();
    assert_eq!(service.router().unfenced_operations(producer), 1);
    assert!(
        service
            .router()
            .cache()
            .lease_depth(sent.decode_lease)
            .is_none()
    );
    control
        .send(
            addr,
            &FRONTIER_PRODUCER,
            FrontierProducer::Drained {
                req_id: ID,
                lease: sent.prefill_lease,
            },
            SendOpts::default(),
        )
        .unwrap();
    service.poll();
    assert_eq!(service.router().unfenced_operations(producer), 0);
    assert_retired(service.router(), &sent);
}

fn recall(r: &mut TestRouter, d: ReplicaId) -> crate::wire::ReleaseDecodeTarget {
    register(r, "spare", ReplicaRole::Decode);
    r.release_decode_target(d, ID);
    r.release_decode_target(d, ID);
    let actions = r.take_actions();
    let [RouterAction::ReleaseDecodeTarget { cmd, .. }] = actions.as_slice() else {
        panic!("one producer recall expected")
    };
    *cmd
}

#[test]
fn recalled_prefill_uses_its_original_prompt_and_another_decoder() {
    for ack_first in [true, false] {
        let (mut r, prompt, prepare, bind) = binding_with_prompt();
        let old = prepare.replica_id;
        r.cluster.replica_mut(old).unwrap().pending_role = Some(ReplicaRole::Prefill);
        let release = recall(&mut r, old);
        let attempt = |p, d| crate::wire::ReleaseDecodeTarget {
            req_id: ID,
            prefill_lease: p,
            decode_lease: d,
        };
        r.on_decode_target_released(attempt(LeaseId(0), prepare.lease));
        r.on_decode_target_released(attempt(prompt.lease, LeaseId(0)));
        assert!(r.bind_pending(&bind));
        assert!(r.take_actions().is_empty());
        if ack_first {
            r.on_decode_target_released(release);
            assert!(!r.bind_pending(&bind));
            r.on_prefill_lead_trigger(PrefillLeadTriggerMsg {
                req_id: ID,
                replica_id: prompt.replica_id,
                prefill_lease: prompt.lease,
                computed_tokens: 16,
                remaining_tokens: 1,
                ready_full_pages: 1,
                remaining_steps_est: 1,
            });
        }
        r.on_prefill_done(PrefillDoneMsg {
            handoff: crate::HandoffDesc {
                req_id: ID,
                prefill_node: prepare.prefill_node,
                prefill_replica: prompt.replica_id,
                prefill_lease: prompt.lease,
                first_token: 7,
                first_token_logprob: None,
                sealed_pages: 1,
                tail_pages: vec![(keel_engine_protocol::KindId(0), prompt.page_tables[0].1[1])],
                state_slots: vec![],
                prompt_usage: Default::default(),
            },
            sealed: vec![(PageKey(17), vec![])],
            error: None,
        });
        r.on_decode_target_released(release);
        r.step();
        assert!(
            matches!(r.take_actions().as_slice(), [RouterAction::CancelOnNode { msg,.. }] if msg.replica_id == Some(old))
        );
        assert_eq!(r.decode_queue_len(), 1);
        assert!(r.cache.lease_depth(prepare.lease).is_some());
        assert_eq!(r.cluster.replica(old).unwrap().reserved_seqs, 0);
        r.on_preparation_cancelled(ID, prepare.lease);
        assert!(r.cache.lease_depth(prepare.lease).is_none());
        r.step();
        let actions = r.take_actions();
        let [RouterAction::StartDecode { cmd, .. }] = actions.as_slice() else {
            panic!("pull handoff expected")
        };
        assert_ne!(cmd.replica_id, old);
        assert_eq!(cmd.handoff.first_token, 7);
        assert_eq!(cmd.handoff.prefill_lease, prompt.lease);
        r.on_preparation_cancelled(ID, prepare.lease);
        r.on_decode_target_released(release);
        assert!(r.cache.lease_depth(cmd.lease).is_some());
    }
}

#[test]
fn recalled_preparation_can_settle_before_the_producer_ack() {
    for error in [false, true] {
        let (mut r, sent, d) = bound();
        let release = recall(&mut r, d);
        if error {
            let mut msg = finish(sent.decode_lease);
            msg.outputs = 0;
            msg.error = Some("prepare failed".into());
            r.on_finish_lease(msg.clone());
            let deadline = r.bound_decode_leases.next_deadline();
            r.on_finish_lease(msg);
            assert_eq!(r.bound_decode_leases.next_deadline(), deadline);
        } else {
            r.on_preparation_cancelled(ID, sent.decode_lease);
        }
        assert!(r.cache.lease_depth(sent.decode_lease).is_some());
        r.on_decode_target_released(release);
        assert!(r.cache.lease_depth(sent.decode_lease).is_none());
        assert!(r.cache.lease_depth(sent.prefill_lease).is_some());
        assert!(r.take_actions().is_empty());
        assert!(r.bound_decode_leases.next_deadline().is_none());
    }
}

#[test]
fn direct_commit_or_client_cancel_can_win_a_recall_race() {
    for cancel in [false, true] {
        let (mut r, sent, d) = bound();
        let release = recall(&mut r, d);
        if cancel {
            r.cancel_job(ID);
            r.on_preparation_cancelled(ID, sent.decode_lease);
        } else {
            r.activated(d, ID, TransferId(sent.decode_lease.0), sent.manifest);
        }
        r.on_decode_target_released(release);
        assert_eq!(r.cache.lease_depth(sent.decode_lease).is_none(), cancel);
        assert!(r.cache.lease_depth(sent.prefill_lease).is_some());
        r.on_prefill_handoff_sent(sent.clone());
        if !cancel {
            assert!(matches!(
                r.active.get(&ID),
                Some(RequestState::Generation(_))
            ));
            r.on_finish_lease(finish(sent.decode_lease));
        }
        assert_retired(&r, &sent);
    }
}

#[test]
fn recalled_decoder_and_failed_remote_prefill_load_retire_independently() {
    for disconnect in [true, false] {
        for producer_first in [true, false] {
            let (mut r, sent, d) = bound();
            let release = recall(&mut r, d);
            r.on_decode_target_released(release);
            let source = register(&mut r, "source", ReplicaRole::Prefill);
            let src = r.cluster.replica(source).unwrap();
            let (node, region) = (src.node_id, src.workspace_regions[0]);
            let Some(RequestState::Prefill(p)) = r.active.get_mut(&ID) else {
                panic!()
            };
            p.p.load_sources.push(node);
            p.p.load_source_regions.push(region);
            if disconnect {
                r.on_node_down(node);
            } else {
                r.on_replica_unhealthy(source, &[region]);
            }
            assert_eq!(r.retiring[&ID].lease, sent.decode_lease);
            assert!(
                matches!(r.active.get(&ID),Some(RequestState::Cancelling(Fence::Single(a))) if a.lease == sent.prefill_lease)
            );
            assert_eq!(
                r.take_actions()
                    .iter()
                    .filter(|a| matches!(a, RouterAction::JobFailed { .. }))
                    .count(),
                1
            );
            let mut error = finish(sent.prefill_lease);
            error.error = Some("cancelled".into());
            if producer_first {
                r.on_finish_lease(error);
                assert!(r.cache.lease_depth(sent.decode_lease).is_some());
                r.on_preparation_cancelled(ID, sent.decode_lease);
            } else {
                r.on_preparation_cancelled(ID, sent.decode_lease);
                assert!(r.cache.lease_depth(sent.prefill_lease).is_some());
                r.on_finish_lease(error);
            }
            assert_retired(&r, &sent);
        }
    }
}

#[test]
fn recall_does_not_wait_twice_for_a_failed_preparation_on_producer_loss() {
    for disconnect in [true, false] {
        let (mut r, sent, d) = bound();
        let release = recall(&mut r, d);
        let Some(RequestState::Prefill(p)) = r.active.get(&ID) else {
            panic!()
        };
        let (node, producer) = (p.p.node, p.p.replica);
        let mut error = finish(sent.decode_lease);
        error.outputs = 0;
        error.error = Some("prepare failed".into());
        r.on_finish_lease(error);
        if disconnect {
            r.on_node_down(node);
        } else {
            r.on_replica_unhealthy(producer, &[]);
        }
        r.on_decode_target_released(release);
        assert!(!r.retiring.contains_key(&ID));
        assert!(!r.active.contains_key(&ID));
        let actions = r.take_actions();
        assert_eq!(
            actions
                .iter()
                .filter(|a| matches!(a, RouterAction::JobFailed { .. }))
                .count(),
            1
        );
        assert!(
            !actions
                .iter()
                .any(|a| matches!(a, RouterAction::CancelOnNode { .. }))
        );
    }
}

#[test]
fn moving_producer_without_a_compatible_resume_peer_keeps_its_binding() {
    let (mut router, prompt, prepare, _) = binding_with_prompt();
    let producer = prompt.replica_id;
    register(&mut router, "next-p", ReplicaRole::Prefill);
    router.cluster.replica_mut(producer).unwrap().pending_role = Some(ReplicaRole::Decode);
    router.release_decode_target(producer, ID);
    assert!(router.take_actions().is_empty());
    assert!(router.active[&ID].owns_lease(prepare.lease));
    assert!(!router.retiring.contains_key(&ID));
    assert_eq!(router.cache.live_lease_count(), 2);
}

#[test]
fn recall_rechecks_when_a_decoder_rejoins_before_prefill_finishes() {
    let (mut r, sent, d) = bound();
    let spare = register(&mut r, "spare", ReplicaRole::Decode);
    r.cluster.replica_mut(spare).unwrap().admin_draining = true;
    r.request_role_change(crate::wire::AdminReplicaRoleReq {
        restart: false,
        replica_id: d,
        expected_generation: 0,
        role: ReplicaRole::Prefill,
        tier: None,
    })
    .unwrap();
    assert!(r.take_actions().is_empty());
    r.cluster.replica_mut(spare).unwrap().admin_draining = false;
    let later = Instant::now() + Duration::from_secs(1);
    r.drive_role_changes(later);
    r.drive_role_changes(later + Duration::from_secs(1));
    let actions = r.take_actions();
    let [RouterAction::ReleaseDecodeTarget { cmd, .. }] = actions.as_slice() else {
        panic!("expected one release on compatible route recovery")
    };
    assert_eq!(cmd.decode_lease, sent.decode_lease);
    r.on_decode_target_released(*cmd);
    r.drive_role_changes(later);
    assert!(matches!(
        r.take_actions().as_slice(),
        [RouterAction::CancelOnNode { .. }]
    ));
    r.on_preparation_cancelled(ID, sent.decode_lease);
    r.drive_role_changes(later);
    assert!(
        matches!(r.take_actions().as_slice(), [RouterAction::SetReplicaRole(c)] if c.replica_id == d)
    );
    assert!(r.active[&ID].owns_lease(sent.prefill_lease));
}

#[test]
fn cancelled_prompt_releases_decoder_once_both_independent_receipts_arrive() {
    for requested in [true, false] {
        let (mut r, sent, d) = bound();
        let release = if requested {
            recall(&mut r, d)
        } else {
            crate::wire::ReleaseDecodeTarget {
                req_id: ID,
                prefill_lease: sent.prefill_lease,
                decode_lease: sent.decode_lease,
            }
        };
        r.cancel_job(ID);
        r.on_decode_target_released(crate::wire::ReleaseDecodeTarget {
            decode_lease: LeaseId(0),
            ..release
        });
        r.on_decode_target_released(release);
        r.on_decode_target_released(release);
        assert!(r.cache.lease_depth(sent.decode_lease).is_some());
        r.on_preparation_cancelled(ID, sent.decode_lease);
        assert_eq!(r.cache.lease_depth(sent.decode_lease).is_none(), requested);
        assert!(r.cache.lease_depth(sent.prefill_lease).is_some());
        r.on_prefill_handoff_sent(sent.clone());
        assert_retired(&r, &sent);
    }
}
