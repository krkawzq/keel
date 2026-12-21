//! Burst of tool responses sharing the move budget and a single source.
use super::*;

fn check_stream(chunks: &[EncodedChunk], prompt: usize, output: usize) {
    let mut entity = Vec::new();
    for (i, chunk) in chunks.iter().enumerate() {
        assert_eq!(chunk.seq, i as u64 + 1);
        assert_eq!(chunk.is_final, i + 1 == chunks.len());
        assert!(!chunk.failed);
        entity.extend_from_slice(&chunk.payload);
    }
    let body = String::from_utf8(entity).unwrap();
    check_tool_sse(&body, prompt, output);
}

#[test]
fn tp4_decode_evacuation_recycles_credits_across_a_failed_export() {
    // Thirty-six live rows exceed the four request credits and the byte budget
    // for a single wave of multi-rank checkpoints.
    const N: usize = 36;
    const DONOR: usize = 2;
    const MIN_OUTPUT: usize = 768;
    // Every prompt (19 through 54 tokens) has progressed into generation.
    const CUT: u64 = 60;
    let cfg = MockConfig {
        exact_resume: true,
        ranks: 4,
        has_handoff: true,
        has_boundary: true,
        support_spec: false,
        vocab_size: 64,
        page_tokens: 16,
        max_batch_tokens: 64,
        max_seqs: N as u32,
        scripted_tokens: Some(vec![17; MIN_OUTPUT + N]),
        ..Default::default()
    };
    let domain = Domain::of(&cfg.capabilities());
    let link = Link::new(LinkConfig {
        name: format!("cohort-{}", NEXT_UDS_ID.fetch_add(1, Ordering::Relaxed)),
        force_encode: true,
        ..Default::default()
    })
    .unwrap();
    let ep = link.endpoint("router", Default::default()).unwrap();
    let addr = ep.addr();
    let mut policy = default_policy();
    policy.handoff_lead = keel_router::LeadStepHandoffPolicy::post_prefill();
    let mut router = Router::new(policy, RouterConfig::default());
    router.set_resource_policy(Policy);
    let mut svc = RouterEndpoint::new(router, link.clone(), ep);
    let pool = make_mt_pool();
    let factory = Arc::new(Tools(synthetic_detokenizer(64), false));
    // A live D import restores its own state. Leave only one ordinary
    // handoff slot on each target for fresh arrivals.
    let mut nodes = elastic_nodes(&cfg, &link, addr, &pool, factory, |i| {
        (2048, if i > DONOR { 1 } else { cfg.max_seqs })
    });
    register_nodes(&link, &mut svc, &mut nodes.iter_mut().collect::<Vec<_>>());
    let ids: Vec<_> = nodes.iter().map(|node| node.replica_ids()[0]).collect();
    for (i, (node, &id)) in nodes.iter_mut().zip(&ids).enumerate() {
        MockScenario {
            completion_delay: Duration::from_millis(2),
            fail_next_export: i == DONOR,
            ..Default::default()
        }
        .apply(node.replica_mut(id).unwrap().engine_client_mut().unwrap())
        .unwrap();
        if i > DONOR {
            svc.router_mut()
                .update_replica_resource(
                    serde_json::from_value(json!({
                        "replica_id":id,"expected_generation":0,"limits":{"decode":0}
                    }))
                    .unwrap(),
                )
                .unwrap();
        }
    }
    let (mux, mut ingress) = ResponseStreamMux::new(
        link.clone(),
        link.endpoint("gateway", Default::default()).unwrap(),
    );
    let bridge = Arc::new(RouterBridge::new(mux.clone(), addr, Duration::from_secs(5)));
    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("batch-stream"))
        .build()
        .unwrap();
    let handle = rt.loops().next().unwrap().clone();
    let mut clients = Vec::new();
    let requests: Vec<u64> = (101..101 + N as u64).collect();
    let (send, receive) = std::sync::mpsc::channel();
    for (i, &id) in requests.iter().enumerate() {
        let prompt = 19 + i;
        let output = MIN_OUTPUT + i;
        let job = make_job(
            id,
            &cfg.model_id,
            "fast",
            &domain,
            vec![8 + i as u32; prompt],
            output as u32,
            mux.ingress_return(),
        );
        let guard = CancelGuard::new(job.req_id, bridge.clone());
        guard.mark_submitted();
        let wait = mux.register_with_router(job.req_id, Surface::Chat, true, Some(addr.peer));
        let done = send.clone();
        clients.push(handle.spawn_local(move || async move {
            match wait.wait(guard).await {
                GatewayResponse::Stream {
                    status,
                    mut chunks,
                    cancel_guard,
                    ..
                } => {
                    assert_eq!(status, 200);
                    let mut frames = Vec::new();
                    while let Some(chunk) = chunks.recv().await {
                        let last = chunk.is_final;
                        frames.push(chunk);
                        if last {
                            break;
                        }
                    }
                    cancel_guard.disarm();
                    done.send((prompt, output, frames)).unwrap();
                }
                GatewayResponse::Immediate { status, body, .. } => {
                    panic!("request {id}: {status} {}", String::from_utf8_lossy(&body))
                }
            }
        }));
        let reply = svc.router_mut().submit_job(job);
        assert!(reply.accepted, "{:?}", reply.reject_error);
    }
    drop(send);
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut submitted = false;
    let mut switched_live = false;
    let mut moved = [false; N];
    loop {
        link.poll();
        svc.poll();
        for node in &mut nodes {
            node.poll();
        }
        ingress.poll();
        let r = svc.router_mut();
        let donor = ids[DONOR];
        if !submitted
            && requests.iter().all(|&id| {
                nodes[DONOR]
                    .replica(donor)
                    .unwrap()
                    .movement_cursor(id)
                    .is_some_and(|c| c >= CUT)
            })
        {
            for &rid in &ids[DONOR + 1..] {
                r.update_replica_resource(
                    serde_json::from_value(json!({
                        "replica_id":rid,"expected_generation":0,"clear_limits":true
                    }))
                    .unwrap(),
                )
                .unwrap();
            }
            let loan = r.handle_loan(LoanRequest::Submit(LoanSpec {
                operation_id: "batch".into(),
                replica_id: donor,
                expected_generation: 0,
                role: ReplicaRole::Prefill,
                tier: None,
            }));
            assert_eq!(loan.status, 202, "{}", loan.body);
            assert!((1..=4).contains(&r.moving_requests()));
            submitted = true;
        }
        if submitted {
            assert_eq!(r.parked_requests(), 0);
            assert!(r.moving_requests() <= 4);
            for (j, &req) in requests.iter().enumerate() {
                moved[j] = moved[j]
                    || nodes.iter().enumerate().skip(DONOR + 1).any(|(i, n)| {
                        n.replica(ids[i])
                            .unwrap()
                            .movement_cursor(req)
                            .is_some_and(|c| c > CUT)
                    });
            }
            if !switched_live && r.cluster().replica(donor).unwrap().role_generation == 1 {
                assert_eq!(
                    r.cluster().replica(donor).unwrap().role,
                    ReplicaRole::Prefill
                );
                assert!(
                    requests.iter().all(|&id| r.contains_request(ReqId(id))),
                    "request completed before role change: {moved:?}"
                );
                for &rid in &ids[DONOR + 1..] {
                    let pool = r.cluster().replica(rid).unwrap().workspace_pool;
                    assert_eq!(r.cache().pool_handoff_available(pool), Some(1));
                }
                switched_live = true;
            }
        }
        if clients.iter().all(|c| c.is_finished())
            && r.active_count() == 0
            && nodes.iter().all(NodeMaster::is_drained)
        {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "submitted={submitted}, switched_live={switched_live}, moved={moved:?}, active={}, moving={}, leases={}",
            r.active_count(),
            r.moving_requests(),
            r.cache().live_lease_count()
        );
        thread::yield_now();
    }
    let mut replies = 0;
    for (prompt, output, frames) in receive.try_iter() {
        check_stream(&frames, prompt, output);
        replies += 1;
    }
    assert_eq!(replies, N);
    assert!(switched_live && moved.iter().all(|&m| m), "{moved:?}");
    assert_eq!(svc.router().cache().live_lease_count(), 0);
    assert_eq!(svc.router().moving_requests(), 0);
    assert_eq!(mux.pending_count(), 0);
    assert_eq!(mux.active_stream_count(), 0);
    rt.shutdown();
}
