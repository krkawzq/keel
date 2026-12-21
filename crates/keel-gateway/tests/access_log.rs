//! Verify request accounting against actual HTTP writes and the asynchronous observer.
use keel_gateway::{
    BoxFuture, CancelGuard, CancelSink, CancelStage, DeliveryMetrics, GatewayHandler,
    GatewayResponse, HttpApiRequest, HttpConfig, HttpServer,
};
use keel_observability::{self as obs, Query, View};
use keel_protocol::Surface;
use keel_router::{EncodedChunk, ReqId};
use keel_runtime::{
    LoopConfig, Runtime,
    sync::{mpsc, oneshot},
};
use std::{
    collections::HashSet,
    io::{Read, Write},
    net::TcpStream,
    sync::Arc,
    time::Duration,
};

struct Sink;
impl CancelSink for Sink {
    fn on_cancel(&self, _: ReqId, _: CancelStage) {}
}

#[derive(Default)]
struct Handler(DeliveryMetrics);
impl GatewayHandler for Handler {
    fn models(&self) -> Vec<String> {
        vec![]
    }
    fn delivery_group<'a>(
        &'a self,
        _: &'a [(String, String)],
    ) -> Option<(&'a DeliveryMetrics, &'a str)> {
        Some((&self.0, "test"))
    }

    fn handle<'a>(&'a self, req: HttpApiRequest) -> BoxFuture<'a, GatewayResponse> {
        Box::pin(async move {
            if req.surface == Surface::CountTokens {
                return GatewayResponse::Immediate {
                    status: 200,
                    content_type: "application/json".into(),
                    body: b"{}".to_vec(),
                };
            }
            if req.body == b"wait" {
                return std::future::pending().await;
            }
            let (tx, rx) = mpsc::bounded(4);
            let failed = req.body == b"fail";
            for (seq, tokens) in [0, 3, 2].into_iter().enumerate() {
                let chunk = EncodedChunk {
                    output_tokens: Some(tokens),
                    generated_tokens: 0,
                    failed: failed && seq == 2,
                    seq: seq as u64,
                    payload: b"data: hidden-output\n\n".to_vec(),
                    is_final: seq == 2 && req.body != b"truncate",
                };
                if failed && seq == 2 {
                    let sender = tx.clone();
                    drop(keel_runtime::spawn_local(async move {
                        keel_runtime::sleep(Duration::from_millis(100)).await;
                        sender.send(chunk).await.unwrap();
                    }));
                } else {
                    tx.try_send(chunk).unwrap();
                }
            }
            GatewayResponse::Stream {
                status: 200,
                content_type: "text/event-stream".into(),
                chunks: rx,
                cancel_guard: CancelGuard::new(ReqId(1), Arc::new(Sink)),
            }
        })
    }
}

#[test]
fn each_http_exchange_has_one_safe_terminal_record_even_after_stream_commit() {
    let collector = obs::start(
        obs::Config {
            stderr: false,
            slow_output_gap_ms: 40,
            ..Default::default()
        },
        "test",
        None,
    )
    .unwrap();
    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("access-test"))
        .build()
        .unwrap();
    let server = HttpServer::bind(HttpConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        trust_traceparent: true,
        cors_allow_origin: Some("https://example.test".to_owned()),
        max_body_bytes: 32,
        sse_keepalive_interval: Duration::from_millis(15),
        ..HttpConfig::default()
    })
    .unwrap();
    let addr = server.local_addr();
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let handler = Arc::new(Handler::default());
    let app = handler.clone();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let _server = rt.loops().next().unwrap().spawn_local(move || async move {
        server
            .serve(
                app,
                Box::pin(async move {
                    let _ = shutdown_rx.await;
                }),
            )
            .await
            .unwrap();
        done_tx.send(()).unwrap();
    });

    let mut ids = HashSet::new();
    for (path, body, status) in [
        ("messages", "hidden-input", 200),
        ("messages", "fail", 200),
        ("responses", "truncate", 200),
        ("messages/count_tokens", "{}", 200),
        ("messages", "012345678901234567890123456789012", 413),
        ("hidden-route", "", 404),
        ("messages", "wait", 0),
    ] {
        let mut socket = TcpStream::connect(addr).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        // An oversized upload is rejected at the header, before 100 Continue.
        let payload = if status == 413 { "" } else { body };
        let request = format!(
            "POST /v1/{path}?key=hidden-query HTTP/1.1\r\nHost: localhost\r\n\
            Authorization: hidden-auth\r\nX-Request-Id: hidden-client\r\n\
            Traceparent: 00-1234567890abcdef1234567890abcdef-abcd1234abcd1234-01\r\n\
            Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            body.len()
        );
        socket.write_all(request.as_bytes()).unwrap();
        if status == 0 {
            drop(socket);
            break;
        }
        let mut response = String::new();
        socket.read_to_string(&mut response).unwrap();
        if body == "fail" {
            assert!(response.contains("e\r\n: keep-alive\n\n\r\n"), "{response}");
        }
        assert!(
            response.starts_with(&format!("HTTP/1.1 {status} ")),
            "{response}"
        );
        assert!(response.contains("Access-Control-Expose-Headers: X-Request-Id\r\n"));
        let id = response
            .lines()
            .find_map(|s| s.strip_prefix("X-Request-Id: "))
            .unwrap();
        assert_eq!(id.len(), 32);
        assert_ne!(id, "hidden-client");
        assert!(ids.insert(id.to_owned()));
    }

    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    let rows = loop {
        collector.flush();
        let rows = obs::query(Query {
            view: View::Requests,
            ..Default::default()
        })
        .unwrap()
        .records;
        if rows.len() >= 7 {
            break rows;
        }
        assert!(std::time::Instant::now() < deadline, "{rows:?}");
        std::thread::sleep(Duration::from_millis(10));
    };
    shutdown_tx.send(()).unwrap();
    done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    rt.shutdown();
    collector.flush();
    let all = obs::query(Query::default()).unwrap().records;
    assert!(!serde_json::to_string(&all).unwrap().contains("hidden-"));
    let starts = all
        .iter()
        .filter(|r| r.event == "request.started")
        .collect::<Vec<_>>();
    assert_eq!(starts.len(), 7);
    assert_eq!(rows.len(), 7);
    for r in starts {
        assert_eq!(r.fields["parent_span_id"], "abcd1234abcd1234");
        assert_eq!(
            rows.iter().filter(|e| e.request_id == r.request_id).count(),
            1
        );
    }
    assert_eq!(obs::status()["active"], 0);
    for r in &rows {
        if r.event == "request.cancelled" {
            assert!(!r.fields.contains_key("http_status"));
            assert_eq!(r.fields["headers_committed"], false);
            assert_eq!(r.fields["error_code"], "client_disconnected");
        } else {
            assert!(ids.remove(&r.request_id));
            assert_eq!(r.fields["headers_committed"], true);
        }
        if r.fields["stream"] == true {
            assert_eq!(r.fields["http_status"], 200);
            assert!(r.fields.contains_key("ttft_us"));
        }
        if r.event == "request.completed" && r.fields["stream"] == true {
            assert_eq!(r.fields["visible_output_tokens"], 5);
        }
        if r.fields
            .get("error_code")
            .is_some_and(|v| v == "upstream_stream_error")
        {
            assert_eq!(r.fields["visible_output_tokens"], 3);
            assert!(r.fields["output_tail_us"].as_u64().unwrap() >= 40_000);
            assert_eq!(r.fields["slow"], true);
            assert!(!r.fields.contains_key("max_output_gap_us"));
        }
    }
    assert!(ids.is_empty());
    for code in [
        "upstream_stream_truncated",
        "upstream_stream_error",
        "payload_too_large",
        "not_found",
    ] {
        assert!(
            rows.iter()
                .any(|r| r.fields.get("error_code").is_some_and(|v| v == code)),
            "{code}: {rows:?}"
        );
    }
    let groups = handler.0.snapshot().groups;
    assert_eq!(groups[0].totals.completed_streams, 1);
    assert_eq!(groups[0].totals.failed, 2);
    assert_eq!(groups[0].totals.cancelled, 1);
}
