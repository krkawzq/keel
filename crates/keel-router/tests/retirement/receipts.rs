use super::*;
use keel_link::{Endpoint, Peer};
use keel_router::wire::{
    FRONTIER_PRODUCER, FrontierProducer, PREFILL_HANDOFF_SENT, RegisterNodeReply,
};

fn register(
    r: &mut Router<DefaultRouterPolicy>,
    ep: &Endpoint,
    name: &str,
    role: ReplicaRole,
) -> RegisterNodeReply {
    r.register_node(
        RegisterNodeReq {
            proc_name: name.into(),
            control_ep: name.into(),
            link_addr: None,
            transport_peer_addr: format!("loopback:{name}"),
            host_mem_bytes: 64 << 30,
            preprocess: None,
            frontier_pools: Vec::new(),
            host_pools: Vec::new(),
            replicas: vec![ReplicaRegistration::Managed(
                keel_router::wire::ManagedRegistration {
                    base_slots_per_kind: vec![],
                    active_slots_per_kind: vec![],
                    receipt: None,
                    role,
                    tier: (role == ReplicaRole::Decode).then(|| TierId::new("fast")),
                    ep_name: name.into(),
                    capabilities: test_caps("test-model", 4),
                    slots_per_kind: vec![16, 4],
                    exports: Vec::new(),
                },
            )],
            node_id: None,
            incarnation: keel_router::IncarnationId(86),
            assignment_generation: 0,
        },
        Some(Peer::LOCAL),
        Some(ep.addr()),
    )
    .unwrap()
}

#[test]
fn retired_push_waits_for_both_physical_users_in_either_order() {
    check_retired_push(Receipt::Sent);
}

#[test]
fn retired_unbound_done_matches_a_late_bind_in_either_order() {
    check_retired_push(Receipt::Done);
}

#[test]
fn retired_unbound_frontier_done_matches_a_late_bind_in_either_order() {
    check_retired_push(Receipt::FrontierDone);
}

#[derive(Clone, Copy)]
enum Receipt {
    Sent,
    Done,
    FrontierDone,
}

fn check_retired_push(report: Receipt) {
    for decoder_first in [true, false] {
        let link = Link::new(LinkConfig {
            name: "retired-push".into(),
            ..Default::default()
        })
        .unwrap();
        let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
        let addr = router_ep.addr();
        let p = link.endpoint("p", EndpointOpts::default()).unwrap();
        let d = link.endpoint("d", EndpointOpts::default()).unwrap();
        let mut r = Router::new(default_policy(), RouterConfig::default());
        let producer = register(&mut r, &p, "p", ReplicaRole::Prefill);
        let decoder = register(&mut r, &d, "d", ReplicaRole::Decode);
        let pool = decoder.replicas[0].workspace().unwrap().workspace_pool;
        assert!(
            r.submit_job(make_job(1, "fast", vec![1; 6], vec![101]))
                .accepted
        );
        let actions = dispatch_with_worker_lead(&mut r);
        let RouterAction::RunPrefill { cmd: pc, .. } = &actions[0] else {
            panic!()
        };
        let RouterAction::PrepareDecode { cmd: dc, .. } = &actions[1] else {
            panic!()
        };
        let receipt = PrefillHandoffSentMsg {
            req_id: ReqId(1),
            prefill_lease: pc.lease,
            decode_lease: dc.lease,
            manifest: [0; 32],
            sealed: vec![],
            sealed_pages: 0,
            error: None,
            ok: true,
            relay_commit: None,
        };
        let reserved = r.cache().pool_available_min(pool);
        assert_ne!(reserved, Some(16));
        let mut service = RouterEndpoint::new(r, link, router_ep);
        if decoder_first {
            service.router_mut().on_node_down(producer.node_id);
        } else {
            // An embedded worker can remain registered while forced stop
            // leaves the producer's last remote write quarantined.
            use keel_router::{CacheDisposition, DrainSpec, NodeCommand, TimeoutAction};
            service
                .router_mut()
                .submit_command(
                    producer.node_id,
                    NodeCommand::Drain(DrainSpec {
                        cache: CacheDisposition::Discard,
                        on_timeout: TimeoutAction::Force,
                        timeout_ms: Some(0),
                        ..Default::default()
                    }),
                )
                .unwrap();
        }
        service.router_mut().take_actions();
        let finish = FinishLeaseMsg {
            output_keys: Vec::new(),
            outputs: 0,
            req_id: ReqId(1),
            lease: dc.lease,
            error: Some("cancelled".into()),
            physical_depth: 0,
            confirmed_tokens: 0,
        };
        if decoder_first {
            service.router_mut().on_finish_lease(finish.clone());
        }
        for wrong in [
            PrefillHandoffSentMsg {
                req_id: ReqId(2),
                ..receipt.clone()
            },
            PrefillHandoffSentMsg {
                prefill_lease: dc.lease,
                ..receipt.clone()
            },
            PrefillHandoffSentMsg {
                decode_lease: pc.lease,
                ..receipt.clone()
            },
        ] {
            p.send(addr, &PREFILL_HANDOFF_SENT, wrong, SendOpts::default())
                .unwrap();
            service.poll();
            assert_eq!(service.router().unfenced_operations(producer.node_id), 1);
            assert_eq!(service.router().cache().pool_available_min(pool), reserved);
        }
        let send = |done: PrefillDoneMsg| {
            match report {
                Receipt::Sent => p.send(
                    addr,
                    &PREFILL_HANDOFF_SENT,
                    receipt.clone(),
                    SendOpts::default(),
                ),
                Receipt::Done => p.send(addr, &PREFILL_DONE, done, SendOpts::default()),
                Receipt::FrontierDone => p.send(
                    addr,
                    &FRONTIER_PRODUCER,
                    FrontierProducer::Done(done),
                    SendOpts::default(),
                ),
            }
            .unwrap()
        };
        let done = PrefillDoneMsg {
            handoff: HandoffDesc {
                req_id: ReqId(1),
                prefill_node: producer.node_id,
                prefill_replica: pc.replica_id,
                prefill_lease: pc.lease,
                first_token: 42,
                first_token_logprob: None,
                sealed_pages: 1,
                tail_pages: vec![],
                state_slots: vec![],
                prompt_usage: PromptUsage::default(),
            },
            sealed: vec![],
            error: None,
        };
        if !matches!(report, Receipt::Sent) {
            let mut wrong = done.clone();
            wrong.handoff.prefill_node = decoder.node_id;
            send(wrong);
            let mut wrong = done.clone();
            wrong.handoff.req_id = ReqId(2);
            send(wrong);
            let mut wrong = done.clone();
            wrong.handoff.prefill_lease = dc.lease;
            send(wrong);
            service.poll();
            assert_eq!(service.router().unfenced_operations(producer.node_id), 1);
            assert_eq!(service.router().cache().pool_available_min(pool), reserved);
        }
        send(done.clone());
        service.poll();
        assert_eq!(service.router().unfenced_operations(producer.node_id), 0);
        if !decoder_first {
            assert_eq!(service.router().cache().pool_available_min(pool), reserved);
            service.router_mut().on_finish_lease(finish);
        }
        send(done);
        service.poll();
        assert_eq!(service.router().retired_nodes()[0].pending_io, 0);
        assert_eq!(service.router().cache().pool_available_min(pool), Some(16));
        assert_eq!(service.router().active_count(), 0);
    }
}

#[test]
fn retired_pull_requires_the_matching_request_and_transfer_before_releasing_source() {
    check_pull_retirement(true, false);
    check_pull_retirement(true, true);
}

#[test]
fn retiring_a_decoder_before_start_delivery_releases_the_source_without_an_ack() {
    check_pull_retirement(false, false);
    check_pull_retirement(false, true);
}

fn check_pull_retirement(delivered: bool, cancel: bool) {
    let link = Link::new(LinkConfig {
        name: "retired-pull".into(),
        ..Default::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let addr = router_ep.addr();
    let p = link.endpoint("p", EndpointOpts::default()).unwrap();
    let d = link.endpoint("d", EndpointOpts::default()).unwrap();
    let mut r = Router::new(post_prefill_policy(), RouterConfig::default());
    let producer = register(&mut r, &p, "p", ReplicaRole::Prefill);
    let decoder = register(&mut r, &d, "d", ReplicaRole::Decode);
    assert!(
        r.submit_job(make_job(1, "fast", vec![1; 6], vec![101]))
            .accepted
    );
    r.step();
    let RouterAction::RunPrefill { cmd: pc, .. } = r.take_actions().pop().unwrap() else {
        panic!()
    };
    r.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: ReqId(1),
            prefill_node: producer.node_id,
            prefill_replica: pc.replica_id,
            prefill_lease: pc.lease,
            first_token: 42,
            first_token_logprob: None,
            sealed_pages: 1,
            tail_pages: vec![(KindId(0), pc.page_tables[0].1[1])],
            state_slots: vec![pc.private_slots[0]],
            prompt_usage: PromptUsage::default(),
        },
        sealed: vec![(PageKey(101), Vec::new())],
        error: None,
    });
    r.step();
    if !delivered {
        assert!(r.cache_mut().grow(pc.lease, 0).is_ok());
        if cancel {
            r.cancel_job(ReqId(1));
        }
        r.on_node_down(decoder.node_id);
        assert!(
            r.take_actions()
                .iter()
                .all(|a| !matches!(a, RouterAction::StartDecode { .. }))
        );
        assert_eq!(r.unfenced_operations(decoder.node_id), 0);
        assert!(r.cache_mut().grow(pc.lease, 0).is_err());
        assert_eq!(r.active_count(), 0);
        return;
    }
    let RouterAction::StartDecode { cmd: dc, .. } = r.take_actions().pop().unwrap() else {
        panic!()
    };
    let mut service = RouterEndpoint::new(r, link, router_ep);
    let receipt = KvLoadedMsg {
        req_id: ReqId(1),
        handoff: Some(keel_engine_protocol::TransferId(dc.lease.0)),
        ticket: dc.load_ticket,
        ok: true,
        error: None,
    };
    p.send(addr, &KV_LOADED, receipt.clone(), SendOpts::default())
        .unwrap();
    service.poll();
    assert!(service.router_mut().cache_mut().grow(pc.lease, 0).is_ok());
    if cancel {
        service.router_mut().cancel_job(ReqId(1));
    }
    service.router_mut().on_node_down(decoder.node_id);
    service.router_mut().take_actions();
    let pending = service.router().unfenced_operations(decoder.node_id);
    assert!(pending > 0);
    for wrong in [
        KvLoadedMsg {
            req_id: ReqId(2),
            ..receipt.clone()
        },
        KvLoadedMsg {
            handoff: Some(keel_engine_protocol::TransferId(pc.lease.0)),
            ticket: None,
            ..receipt.clone()
        },
    ] {
        d.send(addr, &KV_LOADED, wrong, SendOpts::default())
            .unwrap();
        service.poll();
        assert!(service.router_mut().cache_mut().grow(pc.lease, 0).is_ok());
        assert_eq!(
            service.router().unfenced_operations(decoder.node_id),
            pending
        );
    }
    d.send(addr, &KV_LOADED, receipt, SendOpts::default())
        .unwrap();
    service.poll();
    assert_eq!(service.router().unfenced_operations(decoder.node_id), 0);
    assert!(service.router_mut().cache_mut().grow(pc.lease, 0).is_err());
}
