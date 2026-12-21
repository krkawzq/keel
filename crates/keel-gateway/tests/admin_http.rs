use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use keel_gateway::{
    AdminHttpClient, AdminHttpConfig, AdminHttpServer, MediaStash, PreprocessClient,
    PreprocessError, PreprocessHandler, PreprocessInput, PreprocessLocator, PreprocessOutcome,
    PreprocessWorker, PreprocessWorkerSource, ResponseStreamMux, WorkerTarget,
};
use keel_link::{Addr, CallOpts, EndpointOpts, Incoming, Link, LinkConfig, Peer};
use keel_multithread::{LaneConfig, Pool, PoolConfig};
use keel_protocol::Surface;
use keel_router::wire::{
    DecodeMediaReply, DecodeMediaReq, NODE_HELLO, NodeHelloReq, REGISTER_NODE, RegisterNodeReq,
};
use keel_router::{
    HardwareInventory, IncarnationId, IngressReturn, ReqId, Router, RouterConfig, RouterEndpoint,
    RouterSource, TierId, defaults::default_policy,
};
use keel_runtime::sync::oneshot;
use keel_runtime::{Flow, LoopConfig, LoopId, Runtime};
use serde_json::{Value, json};

#[test]
fn admin_router_deadline_returns_gateway_timeout() {
    let link = Link::new_runtime(LinkConfig {
        name: "admin-deadline".into(),
        ..Default::default()
    })
    .unwrap();
    // The destination remains connected but never handles the status RPC.
    let router = link.endpoint("router", Default::default()).unwrap();
    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("admin-deadline"))
        .build()
        .unwrap();
    let lp = rt.loop_handle(LoopId(0));
    let _source = lp.attach(link.runtime_source(|_, _| Flow::Idle).unwrap());
    let server = AdminHttpServer::new(
        AdminHttpConfig {
            bind: "127.0.0.1:0".parse().unwrap(),
            rpc_timeout: Duration::from_millis(50),
            ..Default::default()
        },
        link,
        router.addr(),
    )
    .unwrap();
    let client =
        AdminHttpClient::from_addr(server.local_addr()).with_timeout(Duration::from_secs(3));
    let (stop, shutdown) = oneshot::channel::<()>();
    let _server = server.serve_on(
        &lp,
        Box::pin(async move {
            let _ = shutdown.await;
        }),
    );
    assert_eq!(
        client.request("GET", "/admin/v1/cluster", None).unwrap().0,
        504
    );
    assert_eq!(client.request("GET", "/health", None).unwrap().0, 200);
    let _ = stop.send(());
    rt.shutdown();
}

#[test]
fn admin_http_server_end_to_end_lifecycle_over_tcp() {
    let link = Link::new_runtime(LinkConfig {
        name: "admin-http-cluster".into(),
        ..LinkConfig::default()
    })
    .expect("link");
    let router_link_ep = link
        .endpoint("router", EndpointOpts::default())
        .expect("router ep");
    let router_addr = Addr {
        peer: Peer::LOCAL,
        ep: router_link_ep.id(),
    };

    let router = Router::new(default_policy(), RouterConfig::default()).with_node_assigner(
        |_: &keel_router::NodeState, _: &keel_router::ClusterState| {
            Some(keel_router::NodeAssignment::default())
        },
    );
    let router_svc = RouterEndpoint::new(router, link.clone(), router_link_ep);

    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("admin-http-loop"))
        .build()
        .expect("runtime");
    let loop_handle = rt.loop_handle(LoopId(0));

    let link_src = link.runtime_source(|_, _| Flow::Idle).expect("link source");
    let _link_handle = loop_handle.attach(link_src);
    let _router_handle =
        loop_handle.attach(RouterSource::new(router_svc, Duration::from_millis(10)));

    let admin_cfg = AdminHttpConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        rpc_timeout: Duration::from_secs(5),
        max_body_bytes: 1 << 20,
    };
    let monitor = AdminHttpServer::new(admin_cfg.clone(), link.clone(), router_addr)
        .unwrap()
        .with_read_only_ui(keel_gateway::admin::ReadOnlyUi {
            html: "",
            css: "",
            js: "",
        });
    let monitor_client =
        AdminHttpClient::from_addr(monitor.local_addr()).with_timeout(Duration::from_secs(5));
    let (monitor_tx, monitor_rx) = oneshot::channel::<()>();
    let _monitor_join = monitor.serve_on(
        &loop_handle,
        Box::pin(async move {
            let _ = monitor_rx.await;
        }),
    );

    let server = AdminHttpServer::new(admin_cfg, link.clone(), router_addr)
        .expect("bind AdminHttpServer")
        .with_delivery_metrics(keel_gateway::DeliveryMetrics::default());
    let admin_addr = server.local_addr();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let server_join = server.serve_on(
        &loop_handle,
        Box::pin(async move {
            let _ = shutdown_rx.await;
        }),
    );

    // Register a managed node via NODE_HELLO + REGISTER_NODE so it enters Active lifecycle.
    let mut node_ep = link
        .endpoint("managed-node-ep", EndpointOpts::default())
        .expect("node ep");
    let hello_call = node_ep
        .call(
            router_addr,
            &NODE_HELLO,
            NodeHelloReq {
                await_controller: false,
                node_name: "gpu-node-01".into(),
                proc_name: link.name().to_string(),
                control_ep: "managed-node-ep".into(),
                link_addr: None,
                transport_peer_addr: "loopback:gpu-node-01".into(),
                incarnation: IncarnationId(101),
                labels: Default::default(),
                role_hint: Some("prefill".into()),
                inventory: HardwareInventory {
                    cpu_cores: 16,
                    host_mem_bytes: 64 << 30,
                    ..HardwareInventory::default()
                },
            },
            CallOpts::default(),
        )
        .expect("call NODE_HELLO");
    let hello_reply = loop {
        if let Some(Incoming::Reply { call, result }) =
            node_ep.poll_timeout(Some(Duration::from_secs(2)))
            && call == hello_call
        {
            break result
                .expect("NODE_HELLO rpc ok")
                .take(&NODE_HELLO)
                .expect("decode NODE_HELLO");
        }
    };
    let node_id = hello_reply.node_id;

    let reg_call = node_ep
        .call(
            router_addr,
            &REGISTER_NODE,
            RegisterNodeReq {
                proc_name: link.name().to_string(),
                control_ep: "managed-node-ep".into(),
                link_addr: None,
                transport_peer_addr: "loopback:gpu-node-01".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                host_pools: Vec::new(),
                frontier_pools: Vec::new(),
                replicas: Vec::new(),
                node_id: Some(node_id),
                incarnation: IncarnationId(101),
                assignment_generation: hello_reply.assignment.map_or(0, |a| a.generation),
            },
            CallOpts::default(),
        )
        .expect("call REGISTER_NODE");
    loop {
        if let Some(Incoming::Reply { call, result }) =
            node_ep.poll_timeout(Some(Duration::from_secs(2)))
            && call == reg_call
        {
            let _ = result
                .expect("REGISTER_NODE rpc ok")
                .take(&REGISTER_NODE)
                .expect("decode REGISTER_NODE");
            break;
        }
    }

    let client = AdminHttpClient::from_addr(admin_addr).with_timeout(Duration::from_secs(5));

    // 1. GET /health
    let (status, body) = client.request("GET", "/health", None).expect("GET /health");
    assert_eq!(status, 200);
    let val: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(val["status"], "ok");

    for (framing, expected) in [
        (
            "Content-Length: 0\r\nContent-Length: 1\r\n\r\nx".to_string(),
            400,
        ),
        (
            "Content-Length: 0\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n".to_string(),
            400,
        ),
        ("Transfer-Encoding: unknown\r\n\r\n".to_string(), 400),
        (
            format!(
                "Transfer-Encoding: chunked\r\n\r\n0\r\nX: {}\r\n\r\n",
                "a".repeat(65536)
            ),
            431,
        ),
        (
            "Transfer-Encoding: chunked\r\n\r\n0\r\nX: ok\r\n\r\n".to_string(),
            200,
        ),
    ] {
        let mut stream = TcpStream::connect(admin_addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        write!(
            stream,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n{framing}"
        )
        .unwrap();
        let mut line = String::new();
        BufReader::new(stream).read_line(&mut line).unwrap();
        assert!(line.starts_with(&format!("HTTP/1.1 {expected} ")), "{line}");
    }

    let loans = "/admin/v1/loans";
    for (path, body) in [
        (loans, r#"["probe",99,1,"Prefill",null]"#),
        ("/admin/v1/replicas/role", r#"[false,99,1,"Prefill",null]"#),
        (
            "/admin/v1/replicas/role",
            r#"{"replica_id":99,"role":"Prefill"}"#,
        ),
        ("/admin/v1/migrations/preview", "{"),
        ("/admin/v1/migrations", "{"),
    ] {
        assert_eq!(
            client.request("POST", path, Some(body)).unwrap().0,
            400,
            "{path}"
        );
    }
    let (code, journal) = client.request("GET", loans, None).unwrap();
    assert_eq!(code, 200);
    assert_eq!(
        serde_json::from_str::<Value>(&journal).unwrap()["loans"],
        json!([])
    );
    let spec =
        r#"{"operation_id":"probe","replica_id":999999,"expected_generation":1,"role":"Prefill"}"#;
    for path in ["/admin/v1/loans/preview", loans] {
        assert_eq!(client.request("POST", path, Some(spec)).unwrap().0, 409);
    }
    assert_eq!(
        client
            .request("GET", "/admin/v1/loans/probe", None)
            .unwrap()
            .0,
        404
    );
    assert_eq!(
        client
            .request("POST", "/admin/v1/loans/probe/recall", None)
            .unwrap()
            .0,
        404
    );
    assert_eq!(client.request("GET", loans, None).unwrap().1, journal);

    let resource = "/admin/v1/replicas/resource";
    let (status, body) = client
        .request(
            "POST",
            resource,
            Some(r#"{"replica_id":99,"expected_generation":0,"limits":{"decode":3}}"#),
        )
        .unwrap();
    assert_eq!(status, 404, "{body}");
    assert!(body.contains("unknown replica"));
    let (status, _) = client
        .request(
            "POST",
            resource,
            Some(r#"{"replica_id":99,"expected_generation":0,"limits":{"unknown":3}}"#),
        )
        .unwrap();
    assert_eq!(status, 400);

    let (status, body) = client.request("GET", "/admin/v1/delivery", None).unwrap();
    assert_eq!(status, 200);
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["groups"],
        json!([])
    );
    assert_eq!(
        client
            .request("POST", "/admin/v1/delivery", None)
            .unwrap()
            .0,
        405
    );

    // 2. GET /admin/v1/cluster and GET /admin/v1/nodes
    let (status, body) = client
        .request("GET", "/admin/v1/cluster", None)
        .expect("GET cluster");
    assert_eq!(status, 200);
    let cluster: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(cluster["nodes"].as_array().unwrap().len(), 1);
    assert_eq!(cluster["nodes"][0]["name"], "gpu-node-01");
    assert_eq!(cluster["nodes"][0]["lifecycle"], "Active");

    let (status, body) = client
        .request("GET", "/admin/v1/nodes", None)
        .expect("GET nodes");
    assert_eq!(status, 200);
    let nodes: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(nodes["nodes"].as_array().unwrap().len(), 1);

    // 3. GET /admin/v1/nodes/{id} and GET /admin/v1/nodes/{name} and 404
    let (status, body) = client
        .request("GET", &format!("/admin/v1/nodes/{}", node_id.0), None)
        .expect("GET node by id");
    assert_eq!(status, 200);
    let node_json: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(node_json["node_id"], node_id.0);
    assert_eq!(node_json["name"], "gpu-node-01");

    let (status, _) = client
        .request("GET", "/admin/v1/nodes/gpu-node-01", None)
        .expect("GET node by name");
    assert_eq!(status, 200);

    let (status, _) = client
        .request("GET", "/admin/v1/nodes/999999", None)
        .expect("GET missing node");
    assert_eq!(status, 404);

    let request = |method, path: &str, body: Option<Value>, expected| -> Value {
        let body = body.map(|v| v.to_string());
        let (status, text) = client.request(method, path, body.as_deref()).unwrap();
        assert_eq!(status, expected, "{method} {path}: {text}");
        serde_json::from_str(&text).unwrap()
    };
    let base = "/admin/v1/nodes/gpu-node-01";
    for suffix in ["dependencies", "health"] {
        request("GET", &format!("{base}/{suffix}"), None, 200);
    }
    let cordon = format!("{base}/cordon");
    let stale = request(
        "POST",
        &cordon,
        Some(json!({"expected_incarnation": 102})),
        409,
    );
    assert_eq!(stale["ok"], false);
    assert_eq!(request("GET", base, None, 200)["lifecycle"], "Active");

    // Begin a live watch at the cluster snapshot. A reconnect header takes
    // precedence over the stale query that an EventSource URL may retain.
    let snapshot = request("GET", "/admin/v1/cluster", None, 200);
    let epoch = snapshot["epoch"].as_str().unwrap();
    let after = snapshot["sequence"].as_u64().unwrap();
    let mut watch = TcpStream::connect(admin_addr).unwrap();
    watch
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    write!(
        watch,
        "GET /admin/v1/events?epoch=0&after=0 HTTP/1.1\r\n\
                   Host: localhost\r\nAccept: text/event-stream\r\n\
                   Last-Event-ID: {epoch}:{after}\r\n\r\n"
    )
    .unwrap();
    let mut lines = BufReader::new(watch).lines().map(Result::unwrap);
    assert_eq!(lines.next().unwrap(), "HTTP/1.1 200 OK");
    assert!(
        lines
            .by_ref()
            .take_while(|line| !line.is_empty())
            .any(|line| line.starts_with("Content-Type: text/event-stream"))
    );

    let body = json!({
        "request_id": "maintenance-1",
        "expected_epoch": epoch,
        "expected_incarnation": "101",
    });
    let operation = request("POST", &cordon, Some(body.clone()), 202);
    let id = operation["id"].as_u64().unwrap();
    assert_eq!(request("POST", &cordon, Some(body), 202)["id"], id);
    let record = request("GET", &format!("/admin/v1/operations/{id}"), None, 200);
    assert_eq!(record["node_id"], node_id.0);
    assert_eq!(record["state"], "Succeeded");
    assert_eq!(request("GET", base, None, 200)["lifecycle"], "Cordoned");

    let page = request(
        "GET",
        &format!("/admin/v1/events?epoch={epoch}&after={after}"),
        None,
        200,
    );
    let first = &page["events"][0];
    let sequence = first["sequence"].as_u64().unwrap();
    assert!(sequence > after);
    assert_eq!(
        lines.find(|line| line.starts_with("id:")).unwrap(),
        format!("id: {epoch}:{sequence}")
    );
    let event = lines.next().unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(event.strip_prefix("data: ").unwrap()).unwrap(),
        *first
    );
    drop(lines);
    let mut expired = TcpStream::connect(admin_addr).unwrap();
    expired
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    write!(
        expired,
        "GET /admin/v1/events?epoch=0&after=0 HTTP/1.1\r\n\
                     Host: localhost\r\nAccept: text/event-stream\r\n\r\n"
    )
    .unwrap();
    let reset = BufReader::new(expired)
        .lines()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert!(reset.iter().any(|line| line == "event: reset"));
    let marker = reset
        .iter()
        .find_map(|line| line.strip_prefix("data: "))
        .unwrap();
    let marker: Value = serde_json::from_str(marker).unwrap();
    assert_eq!(marker["reset"], true);
    assert_eq!(marker["epoch"], epoch);

    for path in ["operations", "events", "migrations", "retired-nodes"] {
        let path = format!("/admin/v1/{path}");
        assert_eq!(monitor_client.request("GET", &path, None).unwrap().0, 200);
    }
    assert_eq!(
        monitor_client
            .request("POST", &format!("{base}/resume"), None)
            .unwrap()
            .0,
        405
    );
    assert_eq!(
        monitor_client
            .request("GET", &format!("/admin/v1/operations/{id}"), None)
            .unwrap()
            .0,
        404
    );
    request("POST", &format!("{base}/resume"), None, 202);
    assert_eq!(request("GET", base, None, 200)["lifecycle"], "Active");

    let _ = monitor_tx.send(());
    let _ = shutdown_tx.send(());
    let deadline = Instant::now() + Duration::from_secs(3);
    while !server_join.is_finished() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(5));
    }
    assert!(server_join.is_finished());
    rt.shutdown();
}

struct CountingPreprocessHandler;

impl PreprocessHandler for CountingPreprocessHandler {
    fn preprocess(
        &self,
        input: PreprocessInput,
        _stash: &MediaStash,
        _worker_proc: &str,
    ) -> Result<PreprocessOutcome, PreprocessError> {
        Ok(PreprocessOutcome::CountTokens {
            input_tokens: input.body.len() as u32,
        })
    }

    fn decode_media(
        &self,
        _media_id: [u8; 16],
        _compressed: &[u8],
        _req: &DecodeMediaReq,
    ) -> Result<DecodeMediaReply, PreprocessError> {
        Err(PreprocessError::bad_request("unused", "unused"))
    }
}

struct FailoverLocator {
    proc_name: String,
    dead_ep: String,
    alive_ep: String,
    select_calls: AtomicUsize,
    invalidations: AtomicUsize,
}

impl PreprocessLocator for FailoverLocator {
    fn select_worker(
        &self,
        _model_hint: Option<&str>,
        _body_bytes: u64,
        _has_media_hint: bool,
        _affinity_key: Option<u64>,
    ) -> Option<WorkerTarget> {
        let idx = self.select_calls.fetch_add(1, Ordering::AcqRel);
        let ep_name = if idx == 0 {
            self.dead_ep.clone()
        } else {
            self.alive_ep.clone()
        };
        Some(WorkerTarget {
            proc_name: self.proc_name.clone(),
            ep_name,
        })
    }

    fn invalidate_worker(&self, _model_hint: Option<&str>, _failed: &WorkerTarget) {
        self.invalidations.fetch_add(1, Ordering::AcqRel);
    }
}

fn sample_preprocess_input(req_id: u64) -> PreprocessInput {
    PreprocessInput {
        trace_id: 0,
        key_hints: Default::default(),
        req_id: ReqId(req_id),
        surface: Surface::CountTokens,
        headers: Vec::new(),
        body: b"hello world".to_vec(),
        tier: TierId::new("standard"),
        priority: 0,
        tenant: Vec::new(),
        billing: Default::default(),
        ingress: IngressReturn {
            proc_name: "pp-failover-cluster".into(),
            ep_id: 1,
            link_addr: None,
        },
    }
}

#[test]
fn preprocess_client_failover_retries_on_dead_worker() {
    let link = Link::new_runtime(LinkConfig {
        name: "pp-failover-cluster".into(),
        ..LinkConfig::default()
    })
    .expect("link");
    let pool = Pool::new(PoolConfig {
        threads: 2,
        lanes: vec![LaneConfig::new("pp")],
        ..PoolConfig::default()
    })
    .expect("pool");
    let lane = pool.lane("pp").expect("pp lane");

    // Mount only the surviving worker; `pp-dead` is unbound and returns `NoEndpoint`.
    let alive_ep = link
        .endpoint("pp-alive", EndpointOpts::default())
        .expect("alive ep");
    let worker = PreprocessWorker::new(
        link.name().to_string(),
        alive_ep,
        pool,
        lane,
        Arc::new(CountingPreprocessHandler),
        Arc::new(MediaStash::new(1 << 20)),
    );

    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("pp-failover-loop"))
        .build()
        .expect("runtime");
    let loop_handle = rt.loop_handle(LoopId(0));
    let link_src = link.runtime_source(|_, _| Flow::Idle).expect("link source");
    let _link_handle = loop_handle.attach(link_src);
    let _worker_handle = loop_handle.attach(PreprocessWorkerSource::new(
        worker,
        Duration::from_secs(60),
        Duration::from_secs(5),
    ));

    let client = PreprocessClient::new(link.clone(), Duration::from_secs(5));

    // 1. Synchronous Endpoint failover path.
    let mut caller_ep = link
        .endpoint("gw-sync", EndpointOpts::default())
        .expect("caller ep");
    let locator = FailoverLocator {
        proc_name: link.name().to_string(),
        dead_ep: "pp-dead".into(),
        alive_ep: "pp-alive".into(),
        select_calls: AtomicUsize::new(0),
        invalidations: AtomicUsize::new(0),
    };
    let (target, outcome_res) = client
        .run_with_failover(
            &mut caller_ep,
            &locator,
            Some("test-model"),
            false,
            None,
            sample_preprocess_input(1),
        )
        .expect("sync failover should succeed on surviving worker");
    assert_eq!(target.ep_name, "pp-alive");
    assert_eq!(locator.select_calls.load(Ordering::Acquire), 2);
    assert_eq!(locator.invalidations.load(Ordering::Acquire), 1);
    match outcome_res.expect("preprocess ok") {
        PreprocessOutcome::CountTokens { input_tokens } => assert_eq!(input_tokens, 11),
        other => panic!("unexpected outcome: {other:?}"),
    }

    // 2. Async ResponseStreamMux failover path.
    let mux_ep = link
        .endpoint("gw-async", EndpointOpts::default())
        .expect("mux ep");
    let (mux, mux_src) = ResponseStreamMux::new(link.clone(), mux_ep);
    let _mux_handle = loop_handle.attach(mux_src);

    let async_client = PreprocessClient::new(link.clone(), Duration::from_secs(5));
    let proc_name = link.name().to_string();
    let (res_tx, res_rx) = std::sync::mpsc::channel();
    let _async_join = loop_handle.spawn(async move {
        let mut attempts = 0usize;
        let out = async_client
            .run_async_with_failover(
                &mux,
                |_failed| {
                    attempts += 1;
                    let ep_name = if attempts == 1 {
                        "pp-dead".to_owned()
                    } else {
                        "pp-alive".to_owned()
                    };
                    let proc_name = proc_name.clone();
                    async move { Ok(WorkerTarget { proc_name, ep_name }) }
                },
                sample_preprocess_input(2),
            )
            .await;
        let _ = res_tx.send(out);
    });

    let (async_target, async_res) = res_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("async failover did not finish")
        .expect("async failover ok");
    assert_eq!(async_target.ep_name, "pp-alive");
    match async_res.expect("async preprocess ok") {
        PreprocessOutcome::CountTokens { input_tokens } => assert_eq!(input_tokens, 11),
        other => panic!("unexpected outcome: {other:?}"),
    }

    rt.shutdown();
}

#[test]
fn admin_http_replica_recover_endpoint_and_cluster_health_state() {
    use keel_router::wire::{
        ManagedRegistration, NODE_HEARTBEAT, NodeHeartbeatMsg, RECOVER_REPLICA, ReplicaHealthState,
        ReplicaLoadReport, ReplicaRegistration,
    };

    let link = Link::new_runtime(LinkConfig {
        name: "admin-recover-cluster".into(),
        ..LinkConfig::default()
    })
    .expect("link");
    let router_link_ep = link
        .endpoint("router", EndpointOpts::default())
        .expect("router ep");
    let router_addr = Addr {
        peer: Peer::LOCAL,
        ep: router_link_ep.id(),
    };

    let router = Router::new(default_policy(), RouterConfig::default()).with_node_assigner(
        |_: &keel_router::NodeState, _: &keel_router::ClusterState| {
            Some(keel_router::NodeAssignment::default())
        },
    );
    let router_svc = RouterEndpoint::new(router, link.clone(), router_link_ep);

    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("admin-recover-loop"))
        .build()
        .expect("runtime");
    let loop_handle = rt.loop_handle(LoopId(0));

    let link_src = link.runtime_source(|_, _| Flow::Idle).expect("link source");
    let _link_handle = loop_handle.attach(link_src);
    let _router_handle =
        loop_handle.attach(RouterSource::new(router_svc, Duration::from_millis(5)));

    let admin_cfg = AdminHttpConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        rpc_timeout: Duration::from_secs(5),
        max_body_bytes: 1 << 20,
    };
    let server =
        AdminHttpServer::new(admin_cfg, link.clone(), router_addr).expect("bind AdminHttpServer");
    let admin_addr = server.local_addr();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let server_join = server.serve_on(
        &loop_handle,
        Box::pin(async move {
            let _ = shutdown_rx.await;
        }),
    );

    let mut node_ep = link
        .endpoint("recover-node-ep", EndpointOpts::default())
        .expect("node ep");
    let hello_call = node_ep
        .call(
            router_addr,
            &NODE_HELLO,
            NodeHelloReq {
                await_controller: false,
                node_name: "gpu-node-rec".into(),
                proc_name: link.name().to_string(),
                control_ep: "recover-node-ep".into(),
                link_addr: None,
                transport_peer_addr: "loopback:gpu-node-rec".into(),
                incarnation: IncarnationId(55),
                labels: Default::default(),
                role_hint: Some("hybrid".into()),
                inventory: HardwareInventory::default(),
            },
            CallOpts::default(),
        )
        .expect("hello");
    let deadline = Instant::now() + Duration::from_secs(5);
    let hello_reply = loop {
        if let Some(Incoming::Reply { call, result }) = node_ep.poll()
            && call == hello_call
        {
            break result.unwrap().take(&NODE_HELLO).unwrap();
        }
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(5));
    };
    let assignment_gen = hello_reply.assignment.as_ref().map_or(0, |a| a.generation);

    let managed_reg: ManagedRegistration = serde_json::from_value(json!({
        "receipt": null,
        "role": "Hybrid",
        "tier": "default",
        "ep_name": "h0",
        "capabilities": {
            "protocol_version": 1,
            "engine_name": "mock",
            "build_id": "test",
            "model_id": "recover-test-model",
            "cache_compat": format!("{:032x}", 0x1111u128),
            "page_tokens": 4,
            "vocab_size": 128,
            "max_seqs": 4,
            "max_batch_tokens": 256,
            "max_queue_depth": 2,
            "modes": ["prefill", "chunked_prefill", "decode"],
            "buckets": [],
            "features": [],
            "kv_kinds": [{
                "id": 0,
                "name": "kv",
                "coverage": "every_page",
                "ranks": [{
                    "rank": 0,
                    "slot_bytes": 64,
                    "parts": [{"offset": 0, "len": 64}],
                    "gpu_ordinal": 0,
                    "gpu_uuid": null,
                    "numa": null,
                    "layout": "slot_major",
                    "part_ids": [],
                    "dtype": "bf16",
                    "packing": ""
                }]
            }],
            "extensions": {}
        },
        "slots_per_kind": [16],
        "exports": []
    }))
    .expect("deserialize ManagedRegistration");
    let reg_call = node_ep
        .call(
            router_addr,
            &REGISTER_NODE,
            RegisterNodeReq {
                proc_name: link.name().to_string(),
                control_ep: "recover-node-ep".into(),
                link_addr: None,
                transport_peer_addr: "loopback:gpu-node-rec".into(),
                host_mem_bytes: 0,
                preprocess: None,
                host_pools: vec![],
                frontier_pools: vec![],
                replicas: vec![ReplicaRegistration::Managed(managed_reg)],
                node_id: Some(hello_reply.node_id),
                incarnation: IncarnationId(55),
                assignment_generation: assignment_gen,
            },
            CallOpts::default(),
        )
        .expect("register");
    let reg_reply = loop {
        if let Some(Incoming::Reply { call, result }) = node_ep.poll()
            && call == reg_call
        {
            break result.unwrap().take(&REGISTER_NODE).unwrap();
        }
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(5));
    };
    let replica_id = reg_reply.replicas[0].replica_id;

    // Report replica quarantined with explicit reason via heartbeat.
    node_ep
        .send_notify(
            router_addr,
            &NODE_HEARTBEAT,
            NodeHeartbeatMsg {
                generation: assignment_gen,
                group_usage: vec![],
                node_id: hello_reply.node_id,
                preprocess: None,
                replicas: vec![ReplicaLoadReport {
                    replica_id,
                    healthy: false,
                    replica_epoch: 0,
                    health_state: ReplicaHealthState::Quarantined {
                        epoch: 0,
                        reason: "circuit breaker tripped: simulated crash".into(),
                        failures_in_window: 3,
                        hardware_fault: false,
                    },
                    ..Default::default()
                }],
                incarnation: IncarnationId(55),
                transfer_lanes: Default::default(),
            },
            keel_link::SendOpts::default(),
        )
        .expect("send quarantined heartbeat");

    let client = AdminHttpClient::from_addr(admin_addr).with_timeout(Duration::from_secs(5));
    // Verify GET /admin/v1/cluster exposes replica_epoch & Quarantined reason.
    loop {
        let (status, body) = client.request("GET", "/admin/v1/cluster", None).unwrap();
        assert_eq!(status, 200);
        let v: Value = serde_json::from_str(&body).unwrap();
        let rep = &v["nodes"][0]["replicas"][0];
        if rep["healthy"] == json!(false) {
            assert_eq!(rep["replica_epoch"], json!(0));
            assert_eq!(
                rep["health_state"]["Quarantined"]["reason"],
                json!("circuit breaker tripped: simulated crash")
            );
            assert_eq!(
                rep["health_state"]["Quarantined"]["failures_in_window"],
                json!(3)
            );
            assert_eq!(
                rep["health_state"]["Quarantined"]["hardware_fault"],
                json!(false)
            );
            break;
        }
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(10));
    }

    // Error paths: GET -> 405, unknown replica -> 404, bad id -> 400.
    let (st_405, _) = client
        .request(
            "GET",
            &format!("/admin/v1/replicas/{}/recover", replica_id.0),
            None,
        )
        .unwrap();
    assert_eq!(st_405, 405);
    let (st_404, _) = client
        .request("POST", "/admin/v1/replicas/9999/recover", Some("{}"))
        .unwrap();
    assert_eq!(st_404, 404);
    let (st_400, _) = client
        .request("POST", "/admin/v1/replicas/not-a-num/recover", None)
        .unwrap();
    assert_eq!(st_400, 400);

    // Valid POST /admin/v1/replicas/{id}/recover with force_cold=true -> 200 + RECOVER_REPLICA arrives on node!
    let (st_200, body) = client
        .request(
            "POST",
            &format!("/admin/v1/replicas/{}/recover", replica_id.0),
            Some(r#"{"force_cold":true}"#),
        )
        .unwrap();
    assert_eq!(st_200, 200, "unexpected body: {body}");
    let reply_json: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(reply_json["ok"], json!(true));

    let cmd = loop {
        if let Some(Incoming::Message(env)) = node_ep.poll()
            && env.method() == RECOVER_REPLICA.id()
        {
            break env.take(&RECOVER_REPLICA).unwrap();
        }
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(5));
    };
    assert_eq!(cmd.replica_id, replica_id);
    assert_eq!(cmd.node_id, hello_reply.node_id);
    assert_eq!(cmd.incarnation, IncarnationId(55));
    assert!(cmd.force_cold);

    let _ = shutdown_tx.send(());
    drop(server_join);
    rt.shutdown();
}
