//! Real Link, HTTP response mux, Router, separate CPU fabrics and Step sessions.
use super::*;
use keel_engine_mock::MockScenario;
use keel_gateway::{
    BoxFuture, CancelGuard, GatewayHandler, GatewayResponse, HttpApiRequest, HttpConfig,
    HttpServer, ResponseStreamMux, RouterBridge,
};
use keel_render::{CheckpointError, PortableParserState, ToolIdentity};
use keel_router::resource::{MoveLimits, ResourcePlan, ResourcePolicy, ResourceView};
use keel_router::wire::{LoanRequest, LoanSpec};
use std::io::{Read, Write};
use std::net::TcpStream;

struct Policy;
impl ResourcePolicy for Policy {
    fn plan(&mut self, _: &ResourceView<'_>) -> ResourcePlan {
        ResourcePlan::default()
    }
    fn move_limits(&self) -> Option<MoveLimits> {
        Some(MoveLimits {
            pause: Duration::from_secs(5),
            requests: 4,
            bytes: 256 << 20,
            progress: 4,
        })
    }
}

#[derive(Clone, Default)]
struct Tool(usize, bool);
impl OutputParser for Tool {
    fn push(&mut self, _: u32, _: &str, events: &mut Vec<OutputEvent>) -> Result<(), OutputError> {
        self.0 += 1;
        let start = if self.1 { 48 } else { 1 };
        if self.0 == start {
            events.push(OutputEvent::ToolCallStart {
                index: 0,
                tool: ToolIdentity {
                    name: "lookup".into(),
                    namespace: None,
                    kind: keel_protocol::ToolType::Function,
                },
            });
            events.push(OutputEvent::ToolCallDelta {
                index: 0,
                delta: r#"{"q":""#.into(),
            });
        } else if self.0 == 64 {
            events.push(OutputEvent::ToolCallDelta {
                index: 0,
                delta: format!(r#"{}"}}"#, "x".repeat(self.0 - 2)),
            });
            events.push(OutputEvent::ToolCallEnd { index: 0 });
        }
        Ok(())
    }
    fn snapshot(&self) -> Box<dyn OutputParser> {
        Box::new(self.clone())
    }
    fn usage(&self) -> Usage {
        Usage {
            completion_tokens: self.0,
            reasoning_tokens: 0,
        }
    }
    fn holding(&self) -> bool {
        false
    }
    fn finish(&mut self, _: FinishReason, _: &mut Vec<OutputEvent>) -> Result<(), OutputError> {
        Ok(())
    }
    fn export_portable(&self) -> Result<PortableParserState, CheckpointError> {
        PortableParserState::encode("test.tool", 1, &self.0)
    }
    fn import_portable(&mut self, state: &PortableParserState) -> Result<(), CheckpointError> {
        self.0 = state.decode("test.tool", 1)?;
        Ok(())
    }
}
struct Tools(Detokenizer, bool);
impl StreamOutputFactory for Tools {
    fn build_stream(&self, _: &str, _: &[u8], stop: Vec<String>) -> Result<StreamInit, String> {
        Ok(StreamInit {
            parser: Box::new(Tool(0, self.1)),
            detokenizer: self.0.clone(),
            stop,
        })
    }
}

struct HttpJob {
    bridge: Arc<RouterBridge>,
    job: PreprocessedJob,
}
impl GatewayHandler for HttpJob {
    fn models(&self) -> Vec<String> {
        vec![self.job.model_id.clone()]
    }
    fn handle<'a>(&'a self, req: HttpApiRequest) -> BoxFuture<'a, GatewayResponse> {
        Box::pin(async move {
            let id = self.job.req_id;
            let waiter = self.bridge.mux().register_with_router(
                id,
                req.surface,
                self.job.stream,
                Some(self.bridge.router_addr().peer),
            );
            let guard = CancelGuard::new(id, self.bridge.clone());
            guard.mark_submitted();
            let accepted = self.bridge.submit_job(self.job.clone()).await.unwrap();
            assert!(accepted.accepted, "{:?}", accepted.reject_error);
            waiter.wait(guard).await
        })
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Case {
    Direct,
    Buffered,
    BeforeHead,
    LateRoute,
    Prompt,
    Prebound,
    RoundTrip,
    Park,
    Disconnect,
    ExportFault,
    ImportFault,
    RetrySeat,
    CancelImport,
    CancelDirect,
    Terminal,
}

fn check_tool_sse(sse: &str, prompt: usize, output: usize) -> Option<u64> {
    assert_eq!(sse.matches("data: [DONE]").count(), 1);
    assert_eq!(sse.matches("lookup").count(), 1);
    let mut response_id = None;
    let mut usages = 0;
    let mut args = String::new();
    let mut created = None;
    for line in sse.lines().filter_map(|s| s.strip_prefix("data: ")) {
        if line == "[DONE]" {
            continue;
        }
        let event: Value = serde_json::from_str(line).unwrap();
        if !event["usage"].is_null() {
            usages += 1;
            assert_eq!(event["usage"]["prompt_tokens"], prompt);
            assert_eq!(event["usage"]["completion_tokens"], output);
        }
        let id = event["id"].as_str().unwrap();
        created.get_or_insert(event["created"].as_u64().unwrap());
        assert_eq!(
            response_id.get_or_insert_with(|| id.to_owned()).as_str(),
            id
        );
        if let Some(part) =
            event["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"].as_str()
        {
            args.push_str(part);
        }
    }
    assert_eq!(usages, 1);
    assert_eq!(args, format!(r#"{{"q":"{}"}}"#, "x".repeat(62)));
    created
}

fn elastic_nodes(
    cfg: &MockConfig,
    link: &Link,
    router_addr: Addr,
    pool: &Pool,
    factory: Arc<dyn StreamOutputFactory>,
    capacity: impl Fn(usize) -> (u32, u32),
) -> Vec<NodeMaster> {
    let domain = Domain::of(&cfg.capabilities());
    let sequence = NEXT_UDS_ID.fetch_add(1, Ordering::Relaxed);
    let mut nodes = Vec::new();
    for i in 0..5 {
        let name = format!("move-{sequence}-{i}");
        let role = if i < 2 {
            ReplicaRole::Prefill
        } else {
            ReplicaRole::Decode
        };
        let fabric = Fabric::new(FabricConfig {
            name: name.clone(),
            ..Default::default()
        })
        .unwrap();
        let layouts = Arc::new(Layouts::default());
        let cache = Arc::new(LocalCache::new(domain.clone()));
        let (pages, handoff) = capacity(i);
        let b = build_mock_replica(
            cfg.clone(),
            &fabric,
            &layouts,
            &cache,
            pages,
            if cfg.has_handoff { handoff } else { 0 },
            role,
            role.can_decode().then(|| TierId::new("fast")),
            &name,
        );
        let config = NodeMasterConfig {
            control_ep: name.clone(),
            stream_config: StreamConfig {
                min_tokens: 1,
                first_token_immediate: true,
                max_retries: 0,
                flush: Duration::ZERO,
            },
            ..NodeMasterConfig::new(router_addr, format!("loopback:{name}"))
        };
        nodes.push(
            NodeMaster::new(
                config,
                link.clone(),
                link.endpoint(&name, Default::default()).unwrap(),
                fabric,
                layouts,
                pool,
                pool.lane("stream").unwrap(),
                factory.clone(),
                vec![],
                vec![b.spec],
            )
            .unwrap(),
        );
    }
    nodes
}

fn exercise(case: Case) {
    exercise_layout(case, false);
}

fn exercise_layout(case: Case, mixed_tp4: bool) {
    let sequence = NEXT_UDS_ID.fetch_add(1, Ordering::Relaxed);
    // Leave enough generation after the injected export failure for a
    // retry after the producer thaws and the planner backs off.
    let output_len = match case {
        Case::ExportFault => 512,
        Case::RoundTrip => 128,
        _ => 64,
    };
    let cfg = MockConfig {
        exact_resume: true,
        ranks: if mixed_tp4 { 4 } else { 1 },
        has_handoff: mixed_tp4,
        has_boundary: mixed_tp4,
        support_spec: false,
        vocab_size: 64,
        page_tokens: 16,
        max_batch_tokens: 16,
        max_seqs: 2,
        scripted_tokens: Some(vec![17; output_len]),
        ..Default::default()
    };
    let domain = Domain::of(&cfg.capabilities());
    let link = Link::new(LinkConfig {
        name: format!("live-{sequence}"),
        force_encode: true,
        ..Default::default()
    })
    .unwrap();
    let ep = link.endpoint("router", Default::default()).unwrap();
    let router_addr = ep.addr();
    let mut policy = default_policy();
    policy.handoff_lead = if case == Case::Prebound {
        keel_router::LeadStepHandoffPolicy::new(7, 7)
    } else {
        keel_router::LeadStepHandoffPolicy::post_prefill()
    };
    let mut router = Router::new(policy, RouterConfig::default());
    router.set_resource_policy(Policy);
    let mut svc = RouterEndpoint::new(router, link.clone(), ep);
    let pool = make_mt_pool();
    let factory = Arc::new(Tools(synthetic_detokenizer(64), case == Case::BeforeHead));
    // Keep one route for short prompts while the long continuation is parked.
    // Eight pages cannot hold request 51's nine prompt pages.
    let mut nodes = elastic_nodes(&cfg, &link, router_addr, &pool, factory, |i| {
        let pages = if case == Case::Park && i == 4 { 8 } else { 64 };
        (pages, cfg.max_seqs)
    });
    register_nodes(&link, &mut svc, &mut nodes.iter_mut().collect::<Vec<_>>());
    let ids: Vec<_> = nodes.iter().map(|n| n.replica_ids()[0]).collect();
    if mixed_tp4 {
        for &id in &ids {
            let reg = svc.router().registration(id).unwrap();
            assert_eq!(reg.identity.world_size, 4);
            assert_eq!(reg.kv_kinds.len(), 3);
            assert!(reg.kv_kinds.iter().all(|kind| kind.ranks.len() == 4));
        }
    }
    for (node, &id) in nodes.iter_mut().zip(&ids) {
        MockScenario {
            completion_delay: Duration::from_millis(if case == Case::Prebound { 4 } else { 2 }),
            fail_next_export: case == Case::ExportFault,
            ..Default::default()
        }
        .apply(node.replica_mut(id).unwrap().engine_client_mut().unwrap())
        .unwrap();
    }
    let (mux, mut ingress) = ResponseStreamMux::new(
        link.clone(),
        link.endpoint("http", Default::default()).unwrap(),
    );
    let bridge = Arc::new(RouterBridge::new(
        mux.clone(),
        router_addr,
        Duration::from_secs(3),
    ));
    let mut job = make_job(
        51,
        &cfg.model_id,
        "fast",
        &domain,
        vec![7; 137],
        output_len as u32,
        mux.ingress_return(),
    );
    let streaming = case != Case::Buffered;
    job.stream = streaming;
    let envelope = job.envelope.clone();
    let handler = Arc::new(HttpJob { bridge, job });
    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("elastic-http"))
        .build()
        .unwrap();
    let handle = rt.loops().next().unwrap().clone();
    let server = HttpServer::bind(HttpConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        ..Default::default()
    })
    .unwrap();
    let addr = server.local_addr();
    let (stop, stopped) = keel_runtime::sync::oneshot::channel::<()>();
    let serving = handle.spawn_local(move || async move {
        server
            .serve(
                handler,
                Box::pin(async move {
                    let _ = stopped.await;
                }),
            )
            .await
            .unwrap();
    });
    let disconnect = Arc::new(AtomicBool::new(false));
    let close = disconnect.clone();
    let client = thread::spawn(move || {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let payload = json!({"model":"mock-model","messages":[{"role":"user","content":"q"}],"stream":streaming}).to_string();
        write!(s, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", payload.len(), payload).unwrap();
        let mut data = String::new();
        if matches!(
            case,
            Case::Disconnect | Case::CancelImport | Case::CancelDirect
        ) {
            let end = Instant::now() + Duration::from_secs(9);
            while !close.load(Ordering::Acquire) && Instant::now() < end {
                thread::yield_now();
            }
        } else {
            s.read_to_string(&mut data).unwrap();
        }
        data
    });
    let mut donor = None;
    let mut saw_park = false;
    let mut saw_import = false;
    let mut reopened = false;
    let mut recalled = false;
    let mut resumed_decode = false;
    let mut submitted_fresh = false;
    let mut served_prompt = false;
    let mut priority_verified = false;
    let until = Instant::now() + Duration::from_secs(10);
    loop {
        link.poll();
        svc.poll();
        for n in &mut nodes {
            n.poll();
        }
        ingress.poll();
        let r = svc.router_mut();
        let prompt = matches!(case, Case::Prompt | Case::RoundTrip | Case::Prebound);
        if donor.is_none() {
            let running = ids.iter().enumerate().find(|(i, id)| {
                (*i < 2) == prompt
                    && nodes[*i]
                        .replica(**id)
                        .unwrap()
                        .movement_cursor(51)
                        .is_some_and(|c| {
                            if case == Case::Prebound {
                                nodes[*i].pre_transfer_push_count() > 0
                                    && ids[2..]
                                        .iter()
                                        .any(|&d| r.cluster().replica(d).unwrap().reserved_seqs > 0)
                            } else if prompt {
                                c > 0 && c < 120
                            } else if case == Case::Terminal {
                                c == 199
                            } else {
                                c >= 142
                            }
                        })
            });
            if let Some((_, &id)) = running {
                if matches!(case, Case::Buffered | Case::BeforeHead) {
                    assert_eq!(mux.pending_count(), 1);
                    assert_eq!(mux.active_stream_count(), 0);
                }
                let mut alternatives: Vec<_> =
                    ids[2..].iter().copied().filter(|&rid| rid != id).collect();
                alternatives.sort();
                if case == Case::Park {
                    assert_ne!(id, ids[4]);
                    alternatives.retain(|&rid| rid != ids[4]);
                }
                if matches!(case, Case::ImportFault | Case::RetrySeat) {
                    let i = ids.iter().position(|&rid| rid == alternatives[0]).unwrap();
                    MockScenario {
                        fail_next_import: true,
                        ..Default::default()
                    }
                    .apply(
                        nodes[i]
                            .replica_mut(ids[i])
                            .unwrap()
                            .engine_client_mut()
                            .unwrap(),
                    )
                    .unwrap();
                }
                if matches!(
                    case,
                    Case::RoundTrip
                        | Case::Park
                        | Case::Disconnect
                        | Case::ImportFault
                        | Case::RetrySeat
                        | Case::CancelImport
                ) {
                    for rid in alternatives {
                        r.update_replica_resource(serde_json::from_value(json!({
                            "replica_id":rid,"expected_generation":0,"limits":{"decode":0,"prefill":null,"prefill_pages":null}
                        })).unwrap()).unwrap();
                    }
                }
                // Registration and the control channel can become usable in different turns.
                let mut reconnect = Vec::new();
                if case == Case::LateRoute {
                    for &rid in &ids[2..] {
                        if rid != id {
                            let node = r.cluster().replica(rid).unwrap().node_id;
                            let state = r.cluster_mut().node_mut(node).unwrap();
                            reconnect.push((node, state.control_addr.take().unwrap()));
                        }
                    }
                }
                let spec = LoanSpec {
                    operation_id: "loan".into(),
                    replica_id: id,
                    expected_generation: 0,
                    role: if prompt {
                        ReplicaRole::Decode
                    } else {
                        ReplicaRole::Prefill
                    },
                    tier: prompt.then(|| TierId::new("fast")),
                };
                assert_eq!(
                    r.handle_loan(LoanRequest::Preview(spec.clone())).status,
                    200
                );
                assert_eq!(r.cluster().replica(id).unwrap().pending_role, None);
                let accepted = r.handle_loan(LoanRequest::Submit(spec.clone()));
                assert_eq!(accepted.status, 202, "{}", accepted.body);
                assert_eq!(r.handle_loan(LoanRequest::Submit(spec.clone())).status, 200);
                assert_eq!(
                    r.handle_loan(LoanRequest::Submit(LoanSpec {
                        expected_generation: 1,
                        ..spec
                    }))
                    .status,
                    409
                );
                if case == Case::LateRoute {
                    assert_eq!(r.moving_requests(), 0);
                    let leases = r.cache().live_lease_count();
                    for (node, addr) in reconnect {
                        r.cluster_mut().node_mut(node).unwrap().control_addr = Some(addr);
                    }
                    // Advance only the owner until preflight reserves a destination.
                    // No new response or completion can kick the policy during this interval.
                    let limit = Instant::now() + Duration::from_secs(1);
                    while r.moving_requests() == 0 {
                        assert!(Instant::now() < limit, "lost deferred preflight");
                        assert_eq!(r.cache().live_lease_count(), leases);
                        r.step();
                        thread::sleep(Duration::from_millis(1));
                    }
                    assert_eq!(r.cache().live_lease_count(), leases + 1);
                }
                if case != Case::Prebound {
                    assert_eq!(r.moving_requests(), 1);
                }
                donor = Some(id);
            }
        }
        saw_park |= r.parked_requests() > 0;
        if let Some(source) = donor {
            let generation = r.cluster().replica(source).unwrap().role_generation;
            let imported = ids.iter().enumerate().any(|(i, &id)| {
                source != id
                    && (i < 2) == prompt
                    && nodes[i].replica(id).unwrap().movement_cursor(51).is_some()
            });
            if imported && !saw_import && matches!(case, Case::Buffered | Case::BeforeHead) {
                assert_eq!(mux.pending_count(), 1);
                assert_eq!(mux.active_stream_count(), 0);
            }
            saw_import |= imported;
            if case == Case::RoundTrip {
                let i = ids.iter().position(|&id| id == source).unwrap();
                let cursor = nodes[i].replica(source).unwrap().movement_cursor(51);
                if generation == 1 && !recalled && cursor.is_some_and(|c| c >= 142) {
                    // The loaned decoder is consuming the prompt that moved off it.
                    // Reopen its peers while the tool's arguments are still incomplete.
                    assert!(saw_import);
                    for &rid in &ids[2..] {
                        r.update_replica_resource(
                            serde_json::from_value(json!({
                                "replica_id":rid,"expected_generation":0,"clear_limits":true
                            }))
                            .unwrap(),
                        )
                        .unwrap();
                    }
                    assert_eq!(
                        r.handle_loan(LoanRequest::Recall("loan".into())).status,
                        202
                    );
                    assert_eq!(
                        r.handle_loan(LoanRequest::Recall("loan".into())).status,
                        200
                    );
                    recalled = true;
                }
                if generation == 2 && !resumed_decode {
                    assert!(
                        r.contains_request(ReqId(51)),
                        "recall waited for completion"
                    );
                    assert_eq!(
                        r.cluster().replica(source).unwrap().role,
                        ReplicaRole::Prefill
                    );
                    resumed_decode = ids.iter().enumerate().skip(2).any(|(i, &id)| {
                        nodes[i]
                            .replica(id)
                            .unwrap()
                            .movement_cursor(51)
                            .is_some_and(|c| c > 142)
                    });
                }
            }
            if case == Case::Park && generation == 1 {
                if !submitted_fresh {
                    for &rid in &ids[..2] {
                        r.update_replica_resource(
                            serde_json::from_value(json!({
                                "replica_id": rid, "expected_generation": 0, "limits": {"prefill":0}
                            }))
                            .unwrap(),
                        )
                        .unwrap();
                    }
                    let fresh = make_job(
                        52,
                        &cfg.model_id,
                        "fast",
                        &domain,
                        vec![11; 33],
                        64,
                        mux.ingress_return(),
                    );
                    assert!(r.submit_job(fresh).accepted);
                    submitted_fresh = true;
                }
                let i = ids.iter().position(|id| *id == source).unwrap();
                if !served_prompt && nodes[i].active_prefill_count() != 0 {
                    // Registered P admission needs a reservable D. Close that route
                    // after admission so the handoff must queue behind the resume.
                    assert!(saw_park);
                    r.update_replica_resource(
                        serde_json::from_value(json!({
                            "replica_id": ids[4], "expected_generation": 0, "limits": {"decode":0}
                        }))
                        .unwrap(),
                    )
                    .unwrap();
                    served_prompt = true;
                }
                if !reopened && r.decode_queue_len() == 1 {
                    assert!(served_prompt);
                    let seat = ids[2..]
                        .iter()
                        .copied()
                        .find(|&id| id != source && id != ids[4])
                        .unwrap();
                    r.update_replica_resource(
                        serde_json::from_value(json!({
                            "replica_id": seat, "expected_generation": 0, "limits": {"decode":1}
                        }))
                        .unwrap(),
                    )
                    .unwrap();
                    reopened = true;
                }
                if saw_import && !priority_verified {
                    assert_eq!(r.decode_queue_len(), 1);
                    r.cancel_job(ReqId(52));
                    priority_verified = true;
                }
            } else if saw_park && generation == 1 && !reopened {
                reopened = true;
                if case == Case::Disconnect {
                    disconnect.store(true, Ordering::Release);
                } else {
                    let first = ids[2..]
                        .iter()
                        .copied()
                        .filter(|&id| id != source)
                        .min()
                        .unwrap();
                    for &rid in &ids[2..] {
                        if rid != source && (case != Case::RetrySeat || rid == first) {
                            r.update_replica_resource(
                                serde_json::from_value(json!({
                                    "replica_id":rid,"expected_generation":0,"clear_limits":true
                                }))
                                .unwrap(),
                            )
                            .unwrap();
                        }
                    }
                }
            }
            if matches!(case, Case::CancelImport | Case::CancelDirect)
                && !disconnect.load(Ordering::Acquire)
                && nodes.iter().any(|n| n.inactive_import_count() != 0)
            {
                // The reader exists, but the router has not received a completion fence.
                let leases = r.cache().live_lease_count();
                assert!(leases > 0);
                r.cancel_job(ReqId(51));
                assert_eq!(r.cache().live_lease_count(), leases);
                assert_eq!(r.parked_requests(), usize::from(case == Case::CancelImport));
                assert_eq!(r.moving_requests(), 1);
                disconnect.store(true, Ordering::Release);
            }
            if !r.contains_request(ReqId(51))
                && client.is_finished()
                && generation == 1
                && !recalled
            {
                assert_ne!(case, Case::RoundTrip, "loaned decoder never ran");
                assert_eq!(
                    r.handle_loan(LoanRequest::Recall("loan".into())).status,
                    202
                );
                recalled = true;
            }
            if generation == 2
                && (case != Case::RoundTrip || client.is_finished())
                && r.cache().live_lease_count() == 0
                && r.moving_requests() == 0
                && r.parked_requests() == 0
                && nodes.iter().all(|n| {
                    n.checkpoint_count() == 0
                        && n.inactive_import_count() == 0
                        && n.active_decode_count() == 0
                        && n.active_prefill_count() == 0
                })
            {
                break;
            }
        }
        assert!(
            Instant::now() < until,
            "{case:?} donor {donor:?}, parked {saw_park}, imported {saw_import}"
        );
        thread::yield_now();
    }
    let wire = client.join().unwrap();
    if matches!(case, Case::CancelImport | Case::CancelDirect) {
        assert!(disconnect.load(Ordering::Acquire));
    } else if matches!(case, Case::Disconnect | Case::Terminal) {
        assert!(!saw_import);
    } else {
        assert!(
            saw_import,
            "{case:?} parked={saw_park} served={served_prompt} reopened={reopened}"
        );
    }
    if case == Case::Park {
        assert!(priority_verified);
    }
    let op = svc
        .router_mut()
        .handle_loan(LoanRequest::Get("loan".into()));
    assert_eq!(
        serde_json::from_str::<Value>(&op.body).unwrap()["stage"],
        "returned"
    );
    assert_eq!(svc.router().cache().live_lease_count(), 0);
    assert_eq!(svc.router().moving_requests(), 0);
    assert_eq!(svc.router().parked_requests(), 0);
    if case == Case::RoundTrip {
        assert!(resumed_decode);
    }
    if matches!(
        case,
        Case::Direct | Case::Prompt | Case::RoundTrip | Case::Prebound
    ) {
        assert!(
            !saw_park,
            "an available direct destination must not need staging"
        );
    }
    if matches!(
        case,
        Case::Park | Case::Disconnect | Case::ImportFault | Case::RetrySeat | Case::CancelImport
    ) {
        assert!(saw_park);
    }
    if !matches!(
        case,
        Case::Disconnect | Case::CancelImport | Case::CancelDirect
    ) {
        assert!(wire.starts_with("HTTP/1.1 200"));
        let mut rest = wire.split_once("\r\n\r\n").unwrap().1;
        let (body, created) = if streaming {
            let mut sse = String::new();
            loop {
                let (len, data) = rest.split_once("\r\n").unwrap();
                let n = usize::from_str_radix(len, 16).unwrap();
                if n == 0 {
                    break;
                }
                sse.push_str(&data[..n]);
                rest = data[n..].strip_prefix("\r\n").unwrap();
            }
            let created = check_tool_sse(&sse, 137, output_len);
            (sse, created)
        } else {
            let response: Value = serde_json::from_str(rest).unwrap();
            assert_eq!(response["usage"]["completion_tokens"], output_len);
            assert_eq!(response["usage"]["prompt_tokens"], 137);
            assert_eq!(
                response["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
                format!(r#"{{"q":"{}"}}"#, "x".repeat(62))
            );
            (rest.to_owned(), response["created"].as_u64())
        };
        // Fix the wall-clock field to the first actual frame, then compare
        // the complete HTTP entity with an uninterrupted deterministic encoder.
        let target = keel_response::ResponseTarget {
            req_id: 51,
            model: cfg.model_id,
            envelope,
            stream: streaming,
            include_usage: true,
            prompt_usage: keel_response::PromptUsage {
                prompt_tokens: 137,
                cached_tokens: 0,
            },
            created_at: created,
        };
        let mut parser = Tool(0, case == Case::BeforeHead);
        let mut expected = Vec::new();
        for _ in 0..output_len {
            let mut output = Vec::new();
            parser.push(17, "", &mut output).unwrap();
            expected.extend(output.into_iter().map(keel_stream::StreamEvent::Output));
        }
        expected.push(keel_stream::StreamEvent::Usage(parser.usage()));
        expected.push(keel_stream::StreamEvent::Finish(FinishReason::Length));
        let encode = |events: &[keel_stream::StreamEvent]| {
            let bytes: Vec<_> = keel_response::ResponseEncoder::new(target.clone())
                .push(events)
                .into_iter()
                .flat_map(|f| f.payload)
                .collect();
            String::from_utf8(bytes).unwrap()
        };
        let mut reference = encode(&expected);
        if streaming && body != reference {
            // The two argument fragments may share one parser batch. Only
            // adjacent deltas for the same call can form a single SSE frame.
            use keel_stream::StreamEvent::Output;
            expected.dedup_by(|later, earlier| match (earlier, later) {
                (
                    Output(OutputEvent::ToolCallDelta { index, delta }),
                    Output(OutputEvent::ToolCallDelta {
                        index: next,
                        delta: tail,
                    }),
                ) if index == next => {
                    delta.push_str(tail);
                    true
                }
                _ => false,
            });
            reference = encode(&expected);
        }
        assert_eq!(body, reference);
        assert_eq!(mux.pending_count(), 0);
        assert_eq!(mux.active_stream_count(), 0);
    }
    let _ = stop.send(());
    drop(serving);
    rt.shutdown();
}

#[test]
fn streaming_decode_changes_producer() {
    exercise(Case::Direct);
}
#[test]
fn decode_loan_rechecks_a_late_route_before_drain_completes() {
    exercise(Case::LateRoute);
}
#[test]
fn partial_prefill_changes_producer() {
    exercise(Case::Prompt);
}
#[test]
fn full_destination_reopens_after_loan() {
    exercise(Case::Park);
}
#[test]
fn disconnect_while_parked() {
    exercise(Case::Disconnect);
}
#[test]
fn failed_export_thaws_and_retries_before_drain() {
    exercise(Case::ExportFault);
}
#[test]
fn parked_import_uses_an_alternate_after_rejection() {
    exercise(Case::ImportFault);
}
#[test]
fn parked_import_retries_the_only_open_seat() {
    exercise(Case::RetrySeat);
}
#[test]
fn cancelled_import_retains_lease_until_reader_receipt() {
    exercise(Case::CancelImport);
}
#[test]
fn cancellation_during_direct_import_keeps_both_leases_until_abort() {
    exercise(Case::CancelDirect);
}

#[test]
fn last_sample_wins_freeze() {
    exercise(Case::Terminal);
}

#[test]
fn tp4_mixed_decode_preserves_tool_cursor_and_every_rank() {
    exercise_layout(Case::Direct, true);
}

#[test]
fn tp4_mixed_prefill_resumes_before_handoff() {
    exercise_layout(Case::Prompt, true);
}

#[test]
fn tp4_same_request_leaves_the_loaned_replica_in_both_roles() {
    exercise_layout(Case::RoundTrip, true);
}

#[test]
fn tp4_prefill_loan_migrates_an_already_pushing_prompt() {
    exercise_layout(Case::Prebound, true);
}

#[test]
fn tp4_mixed_parked_import_retries_after_one_target_rejects() {
    exercise_layout(Case::ImportFault, true);
}

#[test]
fn buffered_decode_moves_before_head_and_preserves_usage() {
    exercise(Case::Buffered);
}

#[test]
fn delayed_sse_moves_before_head_and_preserves_output() {
    exercise(Case::BeforeHead);
}

#[path = "elastic_batch.rs"]
mod batch;
