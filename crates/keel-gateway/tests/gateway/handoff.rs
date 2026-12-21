use super::*;
use keel_gateway::handler::GenerationGatewayHandler;
use keel_router::wire::{
    CANCEL_JOB, CLAIM_GATEWAY, REGISTERED_REQUEST, REQUEST_BLOCK_BITS, SUBMIT_JOB, SubmitJobReply,
};

fn connect(addr: std::net::SocketAddr) -> TcpStream {
    let s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    s
}

fn read_until(s: &mut TcpStream, marker: &str) -> String {
    let mut data = String::new();
    let mut buffer = [0u8; 1024];
    while !data.contains(marker) {
        let n = s.read(&mut buffer).unwrap();
        assert_ne!(n, 0, "{data}");
        data.push_str(std::str::from_utf8(&buffer[..n]).unwrap());
    }
    data
}

fn next_request(ep: &mut keel_link::Endpoint) -> keel_link::Request {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(Incoming::Request(request)) = ep.poll() {
            return request;
        }
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
}

#[test]
fn handoff_standby_skips_registration_and_abort_replays_cancels_locally() {
    use std::task::{Context, Poll, Waker};
    let link = Link::new(Default::default()).unwrap();
    let ep = link.endpoint("gateway", Default::default()).unwrap();
    let mut router = link.endpoint("router", Default::default()).unwrap();
    let (mux, _source) = ResponseStreamMux::new(link, ep);
    let bridge = RouterBridge::new(mux, router.addr(), Duration::from_secs(3));
    let ids = ReqIdGenerator::new(128);
    let gate = bridge.handoff();
    let mut cx = Context::from_waker(Waker::noop());
    gate.standby().unwrap();
    assert!(gate.resume().is_err());
    assert!(matches!(
        Box::pin(ids.ensure_registered(&bridge))
            .as_mut()
            .poll(&mut cx),
        Poll::Ready(Err(_))
    ));
    assert!(router.poll().is_none());
    gate.activate().unwrap();
    let mut register = Box::pin(ids.ensure_registered(&bridge));
    assert!(register.as_mut().poll(&mut cx).is_pending());
    let (claim, _responder) = next_request(&mut router).take(&CLAIM_GATEWAY).unwrap();
    assert_eq!(claim.gateway_id, 128);
    gate.pause().unwrap();
    assert!(!gate.quiescent());
    drop(register);
    assert!(gate.quiescent());
    assert!(matches!(router.poll(), Some(Incoming::Cancel(_))));
    bridge.cancel_job(ReqId(17));
    assert!(router.poll().is_none());
    gate.resume().unwrap();
    assert!(gate.accepting());
    let Some(Incoming::Message(cancel)) = router.poll() else {
        panic!()
    };
    assert_eq!(cancel.take(&CANCEL_JOB).unwrap().req_id, ReqId(17));
    assert!(gate.standby().is_err());
}

#[test]
fn handoff_preserves_sse_and_rebinds_disconnects_across_submit_barrier() {
    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("handoff"))
        .build()
        .unwrap();
    let handle = rt.loops().next().unwrap().clone();
    let link = Link::new(LinkConfig {
        name: "a".into(),
        ..Default::default()
    })
    .unwrap();
    let b = Link::new(LinkConfig {
        name: "b".into(),
        listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
        ..Default::default()
    })
    .unwrap();
    let mut old = link.endpoint("router", Default::default()).unwrap();
    let mut new = b.endpoint("router", Default::default()).unwrap();
    let decode = link.endpoint("decode", Default::default()).unwrap();
    let mut worker = link.endpoint("worker", Default::default()).unwrap();
    let peer = link
        .dial(DialSpec {
            name: b.name().into(),
            addr: b.local_addr().unwrap(),
            retry: Retry::Never,
        })
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while link.session(peer).is_none() {
        link.poll();
        b.poll();
        assert!(Instant::now() < deadline);
    }
    let target = Addr { peer, ep: new.id() };
    let ep = link.endpoint("gateway", Default::default()).unwrap();
    let (mux, source) = ResponseStreamMux::new(link.clone(), ep);
    let _mux = handle.attach(source);
    let bridge = RouterBridge::new(mux, old.addr(), Duration::from_secs(5));
    let gate = bridge.handoff();
    let handler = Arc::new(
        GenerationGatewayHandler::from_router(
            Default::default(),
            Arc::new(ReqIdGenerator::new(0)),
            bridge.clone(),
        )
        .with_fixed_worker(WorkerTarget {
            proc_name: link.name().into(),
            ep_name: worker.name().into(),
        }),
    );
    let server = HttpServer::bind(HttpConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        max_concurrent_requests: 2,
        ..Default::default()
    })
    .unwrap();
    let addr = server.local_addr();
    let (stop, stopped) = oneshot::channel::<()>();
    let _server = handle.spawn_local(move || async move {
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

    gate.enable_forwarding();
    gate.pause().unwrap();
    let mut waiting = connect(addr);
    let mut gone = connect(addr);
    for socket in [&mut waiting, &mut gone] {
        socket
            .write_all(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .unwrap();
    }
    let until = Instant::now() + Duration::from_secs(5);
    while gate.queued() != 2 {
        assert!(Instant::now() < until);
        std::thread::yield_now();
    }
    let mut extra = connect(addr);
    extra
        .write_all(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .unwrap();
    assert!(read_until(&mut extra, "\r\n\r\n").starts_with("HTTP/1.1 429"));
    assert_eq!(gate.queued(), 2);
    drop(gone);
    while gate.queued() != 1 {
        assert!(Instant::now() < until);
        std::thread::yield_now();
    }
    assert!(gate.quiescent());
    gate.resume().unwrap();
    let mut response = String::new();
    waiting.read_to_string(&mut response).unwrap();
    assert!(response.starts_with("HTTP/1.1 200"));
    assert_eq!(gate.queued(), 0);
    let mut keep_alive = connect(addr);
    keep_alive
        .write_all(b"HEAD /ready HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .unwrap();
    assert!(read_until(&mut keep_alive, "\r\n\r\n").starts_with("HTTP/1.1 200"));
    let mut uploading = connect(addr);
    uploading.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nTransfer-Encoding: chunked\r\nExpect: 100-continue\r\nX-Keel-Tier: fast\r\n\r\n").unwrap();
    assert!(read_until(&mut uploading, "\r\n\r\n").starts_with("HTTP/1.1 100"));
    let mut client = connect(addr);
    client
        .write_all(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
        )
        .unwrap();
    let (_, registration) = next_request(&mut old).take(&CLAIM_GATEWAY).unwrap();
    registration
        .reply(Ok(REGISTERED_REQUEST >> REQUEST_BLOCK_BITS))
        .unwrap();
    let (input, reply) = next_request(&mut worker).take(&RUN_PREPROCESS).unwrap();
    reply
        .reply(DummyPreprocessHandler.preprocess(input, &MediaStash::new(1024), link.name()))
        .unwrap();
    let (job, submit) = next_request(&mut old).take(&SUBMIT_JOB).unwrap();
    let req_id = job.req_id;
    gate.pause().unwrap();
    gate.prepare_redirect(target).unwrap();
    assert!(!gate.quiescent());
    assert!(gate.redirect(target).is_err());
    assert_eq!(gate.active(), 2);
    keep_alive.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nContent-Length: 32\r\n\r\n").unwrap();
    uploading.write_all(b"2\r\n{}\r\n0\r\n\r\n").unwrap();
    let until = Instant::now() + Duration::from_secs(3);
    while gate.queued() != 2 {
        assert!(Instant::now() < until);
        std::thread::yield_now();
    }
    // There is no admission to the source while uploads wait.
    assert!(old.poll().is_none());

    submit
        .reply(SubmitJobReply {
            req_id,
            accepted: true,
            queue_depth: 1,
            reject_error: None,
        })
        .unwrap();
    let mut output = decode
        .open_stream(
            gate.addr(),
            &RESPONSE_STREAM,
            ResponseHead {
                req_id,
                status_code: 200,
                is_stream: true,
                content_type: "text/event-stream".into(),
            },
            StreamOpts::default(),
        )
        .unwrap();
    let chunk = |seq| EncodedChunk {
        seq,
        output_tokens: None,
        generated_tokens: 0,
        failed: false,
        payload: format!("data: {seq}\n\n").into_bytes(),
        is_final: false,
    };
    output.send(chunk(1)).unwrap();
    assert!(read_until(&mut client, "data: 1").starts_with("HTTP/1.1 200"));
    assert!(gate.quiescent());
    bridge.cancel_job(ReqId(42));
    assert!(old.poll().is_none());
    assert!(
        gate.redirect(Addr {
            peer,
            ep: EpId::of("other")
        })
        .is_err()
    );
    gate.redirect(target).unwrap();
    gate.redirect(target).unwrap();
    assert!(!gate.accepting());
    assert!(gate.resume().is_err());
    assert_eq!(bridge.router_addr(), target);
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    gate.forward_to(listener.local_addr().unwrap()).unwrap();
    let remote = std::thread::spawn(move || {
        for _ in 0..2 {
            let (mut s, _) = listener.accept().unwrap();
            s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            let data = read_until(&mut s, "\r\n\r\n");
            if data.contains("X-Keel-Tier:fast") {
                assert!(!data.to_ascii_lowercase().contains("transfer-encoding"));
                assert!(!data.to_ascii_lowercase().contains("expect:"));
                assert!(data.contains("Content-Length: 2"));
                let mut rest = data.split_once("\r\n\r\n").unwrap().1.as_bytes().to_vec();
                let missing = 2 - rest.len();
                let mut body = vec![0; missing];
                s.read_exact(&mut body).unwrap();
                rest.extend(body);
                assert_eq!(rest, b"{}");
            } else {
                assert!(data.contains("Expect:100-continue"));
                s.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").unwrap();
                let mut body = [0; 32];
                s.read_exact(&mut body).unwrap();
                assert_eq!(body, [b'x'; 32]);
            }
            s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nOK")
                .unwrap();
        }
    });
    assert!(read_until(&mut keep_alive, "\r\n\r\n").starts_with("HTTP/1.1 100"));
    keep_alive.write_all(&[b'x'; 32]).unwrap();
    for socket in [&mut keep_alive, &mut uploading] {
        let mut response = String::new();
        socket.read_to_string(&mut response).unwrap();
        assert!(response.starts_with("HTTP/1.1 200") && response.ends_with("OK"));
    }
    remote.join().unwrap();
    assert_eq!(gate.queued(), 0);
    output.send(chunk(2)).unwrap();
    read_until(&mut client, "data: 2");
    drop(client);
    let mut seen = vec![];
    let deadline = Instant::now() + Duration::from_secs(5);
    while seen.len() < 2 || gate.active() > 0 {
        link.poll();
        b.poll();
        if let Some(Incoming::Message(env)) = new.poll() {
            assert_eq!(env.from().ep, gate.addr().ep);
            seen.push(env.take(&CANCEL_JOB).unwrap().req_id);
        }
        assert!(Instant::now() < deadline, "{seen:?}");
        std::thread::yield_now();
    }
    assert_eq!(seen, [ReqId(42), req_id]);
    assert!(old.poll().is_none());
    let _ = stop.send(());
    rt.shutdown();
}
