use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use bytes::Bytes;
use keel_gateway::http::{
    BoxFuture, GatewayHandler, GatewayResponse, HttpApiRequest, HttpConfig, HttpServer,
};
use keel_gateway::ingress::{ResponseStreamMux, RouterBridge};
use keel_gateway::lifecycle::{CancelGuard, CancelSink, CancelStage, ReqIdGenerator};
use keel_gateway::preprocess::{
    DECODE_MEDIA, DecodeMediaReply, DecodeMediaReq, MediaStash, PreprocessClient, PreprocessError,
    PreprocessHandler, PreprocessInput, PreprocessLocator, PreprocessOutcome, PreprocessWorker,
    PreprocessWorkerSource, RUN_PREPROCESS, WorkerTarget,
};
use keel_gateway::{ApiError, PromptUsage as ResponsePromptUsage, ResponseEncoder, ResponseTarget};
use keel_link::{
    Addr, CallOpts, DialSpec, EndpointOpts, EpId, Incoming, Link, LinkAddr, LinkConfig, Peer,
    Retry, SendOpts, StreamOpts,
};
use keel_multithread::{LaneConfig, Pool, PoolConfig};
use keel_protocol::{Envelope, Surface, ToolType};
use keel_render::{FinishReason, OutputEvent, ToolIdentity, Usage};
use keel_router::wire::{
    DROP_MEDIA, DropMediaMsg, JOB_FAILED, JobFailedMsg, LocatePreprocessReq, PreprocessWorkerInfo,
    REGISTER_NODE, RESPONSE_STREAM, RegisterNodeReq,
};
use keel_router::{
    EncodedChunk, IngressReturn, MediaBlobRef, PageKey, PreprocessedJob, ReqId, ResponseHead,
    Router, RouterConfig, RouterEndpoint, RouterSource, TierId, defaults::default_policy,
};
use keel_runtime::sync::{mpsc, oneshot};
use keel_runtime::{LoopConfig, Runtime, spawn_local};
use keel_stream::StreamEvent;

#[path = "gateway/handoff.rs"]
mod handoff;
#[path = "gateway/program.rs"]
mod program;

fn env_for(surface: Surface) -> Envelope {
    Envelope {
        surface,
        anthropic_version: None,
        anthropic_beta: None,
        include: None,
        reasoning_summary: None,
        reasoning_exclude: None,
        thinking_display: None,
        context_window_capped: false,
    }
}

#[test]
fn response_encoder_formats_chat_anthropic_and_responses_streams_and_json() {
    let tool = ToolIdentity {
        kind: ToolType::Function,
        name: "search".into(),
        namespace: None,
    };
    let events = vec![
        StreamEvent::Output(OutputEvent::Reasoning("plan".into())),
        StreamEvent::Output(OutputEvent::Content("hello ".into())),
        StreamEvent::Output(OutputEvent::Content("world".into())),
        StreamEvent::Output(OutputEvent::ToolCallStart {
            index: 0,
            tool: tool.clone(),
        }),
        StreamEvent::Output(OutputEvent::ToolCallDelta {
            index: 0,
            delta: "{\"q\":\"keel\"}".into(),
        }),
        StreamEvent::Output(OutputEvent::ToolCallEnd { index: 0 }),
        StreamEvent::Usage(Usage {
            completion_tokens: 12,
            reasoning_tokens: 3,
        }),
        StreamEvent::Finish(FinishReason::Eos),
    ];

    // 1. OpenAI Chat SSE
    let mut chat_sse = ResponseEncoder::new(ResponseTarget {
        req_id: 1,
        model: "m1".into(),
        envelope: env_for(Surface::Chat),
        stream: true,
        include_usage: true,
        prompt_usage: ResponsePromptUsage {
            prompt_tokens: 10,
            cached_tokens: 4,
        },
        created_at: None,
    });
    let chunks = chat_sse.push(&events);
    assert!(chat_sse.is_finished());
    let joined: String = chunks
        .iter()
        .map(|c| String::from_utf8_lossy(&c.payload).into_owned())
        .collect();
    assert!(joined.contains("chat.completion.chunk"));
    assert!(joined.contains("reasoning_content"));
    assert!(joined.contains("data: [DONE]\n\n"));
    assert!(joined.contains("\"cached_tokens\":4"));

    // 2. Anthropic Messages SSE
    let mut anth_sse = ResponseEncoder::new(ResponseTarget {
        req_id: 2,
        model: "m1".into(),
        envelope: env_for(Surface::Messages),
        stream: true,
        include_usage: true,
        prompt_usage: ResponsePromptUsage {
            prompt_tokens: 10,
            cached_tokens: 4,
        },
        created_at: None,
    });
    let anth_chunks = anth_sse.push(&events);
    let anth_text: String = anth_chunks
        .iter()
        .map(|c| String::from_utf8_lossy(&c.payload).into_owned())
        .collect();
    assert!(anth_text.contains("event: message_start"));
    assert!(anth_text.contains("thinking_delta"));
    assert!(anth_text.contains("text_delta"));
    assert!(anth_text.contains("input_json_delta"));
    assert!(anth_text.contains("event: message_stop"));

    // 3. OpenAI Responses non-streaming JSON
    let mut resp_json = ResponseEncoder::new(ResponseTarget {
        req_id: 3,
        model: "m1".into(),
        envelope: env_for(Surface::Responses),
        stream: false,
        include_usage: true,
        prompt_usage: ResponsePromptUsage {
            prompt_tokens: 10,
            cached_tokens: 4,
        },
        created_at: None,
    });
    let resp_chunks = resp_json.push(&events);
    assert_eq!(resp_chunks.len(), 1);
    assert!(resp_chunks[0].is_final);
    let parsed: serde_json::Value = serde_json::from_slice(&resp_chunks[0].payload).unwrap();
    assert_eq!(parsed["object"], "response");
    assert_eq!(parsed["status"], "completed");
    assert_eq!(parsed["output"].as_array().unwrap().len(), 3);
}

struct DummyPreprocessHandler;

impl PreprocessHandler for DummyPreprocessHandler {
    fn preprocess(
        &self,
        input: PreprocessInput,
        stash: &MediaStash,
        worker_proc: &str,
    ) -> Result<PreprocessOutcome, PreprocessError> {
        if input.surface == Surface::CountTokens {
            return Ok(PreprocessOutcome::CountTokens {
                input_tokens: input.body.len() as u32,
            });
        }
        let media_id = [0xab; 16];
        let blob_id = stash.insert(input.req_id, media_id, Bytes::from_static(b"fake-jpeg"))?;
        Ok(PreprocessOutcome::Job(Box::new(PreprocessedJob {
            trace_id: 0,
            tokenizer_id: None,
            usage_keys: Vec::new(),
            usage_seed: None,
            shared_page_keys: false,
            cache_domain: None,
            req_id: input.req_id,
            model_id: "demo-model".into(),
            tier: input.tier,
            priority: input.priority,
            tenant: input.tenant,
            billing: input.billing,
            tokens: vec![1, 2, 3, 4],
            page_keys: vec![PageKey(99)],
            media_spans: Vec::new(),
            media_blobs: vec![MediaBlobRef {
                worker_proc: worker_proc.to_string(),
                worker_ep: String::new(),
                worker_link_addr: None,
                blob_id,
                media_id,
                compressed_bytes: 9,
                target_width: 2,
                target_height: 2,
                grid_h: 1,
                grid_w: 1,
            }],
            sampling: Default::default(),
            max_new_tokens: 8,
            stop_strings: Vec::new(),
            stream: true,
            include_usage: false,
            logprobs: None,
            envelope: env_for(input.surface),
            engine_extra: Default::default(),
            output_init: Vec::new(),
            policy_meta: Vec::new(),
            ingress: input.ingress,
        })))
    }

    fn decode_media(
        &self,
        media_id: [u8; 16],
        compressed: &[u8],
        req: &DecodeMediaReq,
    ) -> Result<DecodeMediaReply, PreprocessError> {
        assert_eq!(compressed, b"fake-jpeg");
        Ok(DecodeMediaReply {
            media_id,
            width: req.target_width,
            height: req.target_height,
            grid_h: req.grid_h,
            grid_w: req.grid_w,
            rgb8: vec![255u8; (req.target_width * req.target_height * 3) as usize],
        })
    }
}

#[test]
fn remote_pooled_preprocess_worker_and_deferred_media_decode_over_tcp_link() {
    // Worker node listening on loopback TCP (simulates GPU node's idle Host CPU).
    let worker_link = Link::new(LinkConfig {
        name: "gpu-host-1".into(),
        listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
        ..LinkConfig::default()
    })
    .unwrap();
    let worker_addr = worker_link.local_addr().unwrap();
    let worker_ep = worker_link
        .endpoint("preprocess", EndpointOpts::default())
        .unwrap();

    let pool = Pool::new(PoolConfig {
        threads: 2,
        lanes: vec![LaneConfig::new("request")],
        ..PoolConfig::default()
    })
    .unwrap();
    let lane = pool.lane("request").unwrap();
    let stash = Arc::new(MediaStash::new(1 << 20));
    let mut worker = PreprocessWorker::new(
        "gpu-host-1".into(),
        worker_ep,
        pool,
        lane,
        Arc::new(DummyPreprocessHandler),
        stash.clone(),
    );

    // Gateway node dialing the remote worker node.
    let gw_link = Link::new(LinkConfig {
        name: "gateway-0".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let _ = gw_link.dial(DialSpec {
        name: "gpu-host-1".into(),
        addr: worker_addr,
        retry: Retry::Never,
    });
    let mut gw_ep = gw_link.endpoint("gw", EndpointOpts::default()).unwrap();

    // Wait for TCP handshake to complete.
    let deadline = Instant::now() + Duration::from_secs(5);
    let client = PreprocessClient::new(gw_link.clone(), Duration::from_secs(5));
    let target = WorkerTarget {
        proc_name: "gpu-host-1".into(),
        ep_name: "preprocess".into(),
    };
    let call_id = loop {
        gw_link.poll();
        worker_link.poll();
        worker.poll();
        match client.submit(
            &gw_ep,
            &target,
            PreprocessInput {
                trace_id: 0,
                key_hints: Default::default(),
                req_id: ReqId(42),
                surface: Surface::Chat,
                headers: Vec::new(),
                body: br#"{"messages":[{"role":"user","content":"hi"}]}"#.to_vec(),
                tier: TierId::new("fast"),
                priority: 1,
                tenant: b"t1".to_vec(),
                billing: Default::default(),
                ingress: IngressReturn {
                    proc_name: "gateway-0".into(),
                    ep_id: 1,
                    link_addr: None,
                },
            },
        ) {
            Ok(id) => break id,
            Err(_) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(5)),
            Err(e) => panic!("failed to submit remote preprocess: {e}"),
        }
    };

    // Drive until Phase-A reply arrives.
    let job = loop {
        gw_link.poll();
        worker_link.poll();
        worker.poll();
        if let Some(Incoming::Reply { call, result }) = gw_ep.poll() {
            assert_eq!(call, call_id);
            match result.unwrap().take(&RUN_PREPROCESS).unwrap().unwrap() {
                PreprocessOutcome::Job(j) => break *j,
                other => panic!("unexpected outcome {other:?}"),
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for preprocess"
        );
        std::thread::sleep(Duration::from_millis(2));
    };
    assert_eq!(job.req_id, ReqId(42));
    assert_eq!(job.media_blobs.len(), 1);
    assert_eq!(stash.used_bytes(), 9);

    // Phase B: deferred pixel decode by blob_id.
    let blob = &job.media_blobs[0];
    let dec_call = gw_ep
        .call(
            target.resolve_addr(&gw_link),
            &DECODE_MEDIA,
            DecodeMediaReq {
                req_id: ReqId(42),
                blob_id: blob.blob_id,
                target_width: blob.target_width,
                target_height: blob.target_height,
                grid_h: blob.grid_h,
                grid_w: blob.grid_w,
            },
            CallOpts::default(),
        )
        .unwrap();

    let decoded = loop {
        gw_link.poll();
        worker_link.poll();
        worker.poll();
        if let Some(Incoming::Reply { call, result }) = gw_ep.poll() {
            assert_eq!(call, dec_call);
            break result.unwrap().take(&DECODE_MEDIA).unwrap().unwrap();
        }
        assert!(Instant::now() < deadline, "timed out waiting for decode");
        std::thread::sleep(Duration::from_millis(2));
    };
    assert_eq!(decoded.rgb8.len(), 12);

    // Drop media blob via DROP_MEDIA message and confirm stash memory drops back to 0.
    gw_ep
        .send(
            target.resolve_addr(&gw_link),
            &DROP_MEDIA,
            DropMediaMsg {
                req_id: ReqId(42),
                blob_ids: vec![blob.blob_id],
            },
            SendOpts::default(),
        )
        .unwrap();
    loop {
        gw_link.poll();
        worker_link.poll();
        worker.poll();
        if stash.used_bytes() == 0 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for stash drop"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

struct FlagCancelSink {
    cancelled: AtomicBool,
}

impl CancelSink for FlagCancelSink {
    fn on_cancel(&self, _req_id: ReqId, _stage: CancelStage) {
        self.cancelled.store(true, Ordering::SeqCst);
    }
}

struct TestGatewayHandler {
    delivery: keel_gateway::DeliveryMetrics,
    ids: ReqIdGenerator,
    cancel_sink: Arc<FlagCancelSink>,
}

impl GatewayHandler for TestGatewayHandler {
    fn delivery_group<'a>(
        &'a self,
        _: &'a [(String, String)],
    ) -> Option<(&'a keel_gateway::DeliveryMetrics, &'a str)> {
        Some((&self.delivery, "fast"))
    }

    fn models(&self) -> Vec<String> {
        vec!["demo-model".into()]
    }

    fn handle<'a>(&'a self, req: HttpApiRequest) -> BoxFuture<'a, GatewayResponse> {
        Box::pin(async move {
            assert!(
                !req.headers
                    .iter()
                    .any(|(name, _)| name.eq_ignore_ascii_case("X-Offset"))
            );
            let req_id = self.ids.next();
            let guard = CancelGuard::new(req_id, self.cancel_sink.clone());
            guard.mark_submitted();
            let (tx, rx) = mpsc::bounded(8);
            drop(spawn_local(async move {
                let mut enc = ResponseEncoder::new(ResponseTarget {
                    req_id: req_id.0,
                    model: "demo-model".into(),
                    envelope: env_for(req.surface),
                    stream: true,
                    include_usage: false,
                    prompt_usage: ResponsePromptUsage {
                        prompt_tokens: 4,
                        cached_tokens: 0,
                    },
                    created_at: None,
                });
                let frames = enc.push_progress(
                    &[
                        StreamEvent::Output(OutputEvent::Content("hi!".into())),
                        StreamEvent::Output(OutputEvent::Content(" now".into())),
                        StreamEvent::Finish(FinishReason::Eos),
                    ],
                    &[Some(1), Some(2)],
                    &[1, 3, 3],
                );
                for f in frames {
                    let c = EncodedChunk {
                        output_tokens: f.output_tokens,
                        generated_tokens: if f.is_final { 0 } else { f.generated_tokens },
                        failed: f.failed,
                        seq: f.seq,
                        payload: f.payload,
                        is_final: f.is_final,
                    };
                    if tx.send(c).await.is_err() {
                        break;
                    }
                }
            }));
            GatewayResponse::Stream {
                status: 200,
                content_type: "text/event-stream; charset=utf-8".into(),
                chunks: rx,
                cancel_guard: guard,
            }
        })
    }
}

struct TestExtension;

impl keel_gateway::SseExtension for TestExtension {
    fn negotiate(
        &self,
        _surface: Option<Surface>,
        headers: &mut Vec<(String, String)>,
    ) -> Result<Option<keel_gateway::SseMetadata>, ApiError> {
        let mut requested = None;
        headers.retain(|(name, value)| {
            if name.eq_ignore_ascii_case("X-Offset") {
                requested = Some(value == "v1");
                return false;
            }
            true
        });
        match requested {
            None => Ok(None),
            Some(false) => Err(ApiError::unavailable(
                "unsupported_offset",
                "Invalid offset",
            )),
            Some(true) => {
                let mut generated = 0;
                keel_gateway::SseMetadata::new(move |chunk, fields| {
                    generated = generated.max(chunk.generated_tokens);
                    fields.push("offset", generated)
                })
                .with_header("X-Offset", "v1")
                .map(Some)
            }
        }
    }
}

#[test]
fn http_server_serves_health_models_and_streaming_chat_on_keel_runtime() {
    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("gw"))
        .build()
        .unwrap();
    let server = HttpServer::bind(HttpConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        ..HttpConfig::default()
    })
    .unwrap();
    let server = server.with_sse_extension(Some(Arc::new(TestExtension)));
    let addr = server.local_addr();
    let cancel_sink = Arc::new(FlagCancelSink {
        cancelled: AtomicBool::new(false),
    });
    let delivery = keel_gateway::DeliveryMetrics::default();
    let handler = Arc::new(TestGatewayHandler {
        delivery: delivery.clone(),
        ids: ReqIdGenerator::new(1),
        cancel_sink: cancel_sink.clone(),
    });
    let (stop_tx, stop_rx) = oneshot::channel::<()>();

    let srv_handle = rt.loops().next().unwrap().spawn_local(move || async move {
        let _ = server
            .serve(
                handler,
                Box::pin(async move {
                    let _ = stop_rx.await;
                }),
            )
            .await;
    });

    // 1. GET /health
    let mut sock = TcpStream::connect(addr).unwrap();
    sock.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    sock.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut resp = String::new();
    sock.read_to_string(&mut resp).unwrap();
    assert!(resp.starts_with("HTTP/1.1 200 OK"));
    assert!(resp.contains(r#"{"status":"ok"}"#));

    // 2. POST /v1/chat/completions (streaming SSE)
    let mut sock = TcpStream::connect(addr).unwrap();
    sock.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    let body =
        br#"{"model":"demo-model","stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    sock.write_all(req.as_bytes()).unwrap();
    sock.write_all(body).unwrap();
    let mut sse = String::new();
    sock.read_to_string(&mut sse).unwrap();
    assert!(sse.starts_with("HTTP/1.1 200 OK"));
    assert!(sse.contains("text/event-stream"));
    assert!(sse.contains("hi!"));
    assert!(sse.contains("data: [DONE]"));
    assert!(!cancel_sink.cancelled.load(Ordering::SeqCst));
    let groups = delivery.snapshot().groups;
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].totals.completed_streams, 1);
    assert_eq!(groups[0].ttft_us.samples, 1);
    assert_eq!(groups[0].output_tokens_per_second.samples, 1);
    assert!(!sse.contains("offset"));

    let mut pipeline = TcpStream::connect(addr).unwrap();
    pipeline
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    pipeline.write_all(concat!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
        "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
        "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: 2\r\n\r\n{}"
    ).as_bytes()).unwrap();
    let mut wire = String::new();
    pipeline.read_to_string(&mut wire).unwrap();
    let mut replies = wire.split("HTTP/1.1 200 OK\r\n");
    assert_eq!(replies.next(), Some(""));
    for terminal in [
        "data: [DONE]",
        "event: message_stop",
        "event: response.completed",
    ] {
        let reply = replies.next().unwrap();
        assert!(reply.contains(terminal), "{reply}");
        assert!(reply.ends_with("\r\n0\r\n\r\n"));
    }
    assert!(replies.next().is_none());
    assert!(!cancel_sink.cancelled.load(Ordering::SeqCst));

    for path in ["chat/completions", "responses"] {
        for valid in [true, false] {
            let mut socket = TcpStream::connect(addr).unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(3)))
                .unwrap();
            let value = if valid { "v1" } else { "unknown" };
            let request = format!(
                "POST /v1/{path} HTTP/1.1\r\nHost: localhost\r\nX-Offset: {value}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
            );
            socket.write_all(request.as_bytes()).unwrap();
            let mut reply = String::new();
            socket.read_to_string(&mut reply).unwrap();
            if valid {
                assert_eq!(reply.matches("X-Offset: v1\r\n").count(), 1);
                let counts: Vec<_> = reply
                    .lines()
                    .filter_map(|line| line.strip_prefix("offset: "))
                    .map(|value| value.parse::<u32>().unwrap())
                    .collect();
                assert!(counts.is_sorted());
                assert_eq!(counts.last(), Some(&3));
                assert!(reply.contains("offset: 1\ndata:"));
                assert!(reply.contains("offset: 3\ndata:"));
                assert_eq!(
                    reply.matches("offset: ").count(),
                    reply.matches("\ndata:").count()
                );
            } else {
                assert!(reply.starts_with("HTTP/1.1 503"));
                assert!(!reply.contains("offset:"));
            }
        }
    }

    let _ = stop_tx.send(());
    drop(srv_handle);
    rt.shutdown();
}

struct SlowStreamHandler {
    delivery: keel_gateway::DeliveryMetrics,
    ids: ReqIdGenerator,
    cancel_sink: Arc<FlagCancelSink>,
}

impl GatewayHandler for SlowStreamHandler {
    fn delivery_group<'a>(
        &'a self,
        _: &'a [(String, String)],
    ) -> Option<(&'a keel_gateway::DeliveryMetrics, &'a str)> {
        Some((&self.delivery, "fast"))
    }

    fn models(&self) -> Vec<String> {
        vec!["demo-model".into()]
    }

    fn handle<'a>(&'a self, req: HttpApiRequest) -> BoxFuture<'a, GatewayResponse> {
        Box::pin(async move {
            let req_id = self.ids.next();
            let guard = CancelGuard::new(req_id, self.cancel_sink.clone());
            guard.mark_submitted();
            let (tx, rx) = mpsc::bounded(4);
            drop(spawn_local(async move {
                let mut enc = ResponseEncoder::new(ResponseTarget {
                    req_id: req_id.0,
                    model: "demo-model".into(),
                    envelope: env_for(req.surface),
                    stream: true,
                    include_usage: false,
                    prompt_usage: ResponsePromptUsage::default(),
                    created_at: None,
                });
                // Emit continuous chunks until the client disconnects and closes the channel.
                for i in 0..200u32 {
                    let frames = enc.push(&[StreamEvent::Output(OutputEvent::Content(format!(
                        "tok-{i} "
                    )))]);
                    for f in frames {
                        let c = EncodedChunk {
                            output_tokens: f.output_tokens,
                            generated_tokens: f.generated_tokens,
                            failed: f.failed,
                            seq: f.seq,
                            payload: f.payload,
                            is_final: f.is_final,
                        };
                        if tx.send(c).await.is_err() {
                            return;
                        }
                    }
                    keel_runtime::sleep(Duration::from_millis(10)).await;
                }
            }));
            GatewayResponse::Stream {
                status: 200,
                content_type: "text/event-stream; charset=utf-8".into(),
                chunks: rx,
                cancel_guard: guard,
            }
        })
    }
}

#[test]
fn http_client_disconnect_mid_stream_triggers_cancel_guard() {
    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("gw-cancel"))
        .build()
        .unwrap();
    let server = HttpServer::bind(HttpConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        ..HttpConfig::default()
    })
    .unwrap();
    let addr = server.local_addr();
    let cancel_sink = Arc::new(FlagCancelSink {
        cancelled: AtomicBool::new(false),
    });
    let delivery = keel_gateway::DeliveryMetrics::default();
    let handler = Arc::new(SlowStreamHandler {
        delivery: delivery.clone(),
        ids: ReqIdGenerator::new(2),
        cancel_sink: cancel_sink.clone(),
    });
    let (stop_tx, stop_rx) = oneshot::channel::<()>();

    let srv_handle = rt.loops().next().unwrap().spawn_local(move || async move {
        let _ = server
            .serve(
                handler,
                Box::pin(async move {
                    let _ = stop_rx.await;
                }),
            )
            .await;
    });

    {
        let mut sock = TcpStream::connect(addr).unwrap();
        sock.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let body =
            br#"{"model":"demo-model","stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        sock.write_all(req.as_bytes()).unwrap();
        sock.write_all(body).unwrap();
        // Read just the start of the SSE response, then drop the TCP connection abruptly.
        let mut head = [0u8; 256];
        let n = sock.read(&mut head).unwrap();
        assert!(n > 0);
    }

    let deadline = Instant::now() + Duration::from_secs(3);
    while !cancel_sink.cancelled.load(Ordering::SeqCst) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        cancel_sink.cancelled.load(Ordering::SeqCst),
        "expected CancelGuard to fire after client mid-stream disconnect"
    );
    while delivery.snapshot().groups[0].totals.active > 0 && Instant::now() < deadline {
        std::thread::yield_now();
    }
    assert_eq!(delivery.snapshot().groups[0].totals.cancelled, 1);

    let _ = stop_tx.send(());
    drop(srv_handle);
    rt.shutdown();
}

struct MuxStreamHandler {
    ids: ReqIdGenerator,
    mux: ResponseStreamMux,
    cancel_sink: Arc<FlagCancelSink>,
    notify_decode: mpsc::UnboundedSender<(ReqId, Surface)>,
}

impl GatewayHandler for MuxStreamHandler {
    fn models(&self) -> Vec<String> {
        vec!["demo-model".into()]
    }

    fn handle<'a>(&'a self, req: HttpApiRequest) -> BoxFuture<'a, GatewayResponse> {
        Box::pin(async move {
            let req_id = self.ids.next();
            let guard = CancelGuard::new(req_id, self.cancel_sink.clone());
            let waiter = self.mux.register(req_id, req.surface, true);
            guard.mark_submitted();
            let _ = self.notify_decode.send((req_id, req.surface));
            waiter.wait(guard).await
        })
    }
}

#[test]
fn response_stream_mux_streams_sse_over_keel_link_through_http_server() {
    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("gw-mux-sse"))
        .build()
        .unwrap();
    let link = Link::new(LinkConfig {
        name: "gw-sse-proc".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let gw_ep = link
        .endpoint("gw-ingress", EndpointOpts::default())
        .unwrap();
    let decode_ep = link
        .endpoint("decode-master", EndpointOpts::default())
        .unwrap();

    let (mux, mux_source) = ResponseStreamMux::new(link.clone(), gw_ep);
    let ingress = mux.ingress_return();
    assert_eq!(ingress.proc_name, "gw-sse-proc");

    let loop_handle = rt.loops().next().unwrap().clone();
    let mux_handle = loop_handle.attach(mux_source);

    let (decode_tx, mut decode_rx) = mpsc::unbounded::<(ReqId, Surface)>();
    let cancel_sink = Arc::new(FlagCancelSink {
        cancelled: AtomicBool::new(false),
    });
    let handler = Arc::new(MuxStreamHandler {
        ids: ReqIdGenerator::new(3),
        mux: mux.clone(),
        cancel_sink: cancel_sink.clone(),
        notify_decode: decode_tx,
    });

    let server = HttpServer::bind(HttpConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        ..HttpConfig::default()
    })
    .unwrap();
    let addr = server.local_addr();
    let (stop_tx, stop_rx) = oneshot::channel::<()>();

    // Simulated Decode Node Master streaming encoded SSE chunks directly over `RESPONSE_STREAM`.
    let decode_ingress = ingress.clone();
    let decode_task = loop_handle.spawn_local(move || async move {
        if let Some((req_id, surface)) = decode_rx.recv().await {
            let target = Addr {
                peer: Peer::LOCAL,
                ep: EpId(decode_ingress.ep_id),
            };
            let mut tx = decode_ep
                .open_stream(
                    target,
                    &RESPONSE_STREAM,
                    ResponseHead {
                        req_id,
                        status_code: 200,
                        content_type: "text/event-stream; charset=utf-8".into(),
                        is_stream: true,
                    },
                    StreamOpts::default(),
                )
                .unwrap();

            let mut enc = ResponseEncoder::new(ResponseTarget {
                req_id: req_id.0,
                model: "demo-model".into(),
                envelope: env_for(surface),
                stream: true,
                include_usage: false,
                prompt_usage: ResponsePromptUsage {
                    prompt_tokens: 5,
                    cached_tokens: 0,
                },
                created_at: None,
            });
            for frame in enc.push(&[
                StreamEvent::Output(OutputEvent::Content("hello ".into())),
                StreamEvent::Output(OutputEvent::Content("mux!".into())),
                StreamEvent::Finish(FinishReason::Eos),
            ]) {
                tx.send(EncodedChunk {
                    output_tokens: frame.output_tokens,
                    generated_tokens: frame.generated_tokens,
                    failed: frame.failed,
                    seq: frame.seq,
                    payload: frame.payload,
                    is_final: frame.is_final,
                })
                .unwrap();
            }
            tx.end().unwrap();
        }
    });

    let srv_handle = loop_handle.spawn_local(move || async move {
        let _ = server
            .serve(
                handler,
                Box::pin(async move {
                    let _ = stop_rx.await;
                }),
            )
            .await;
    });

    let mut sock = TcpStream::connect(addr).unwrap();
    sock.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    let body =
        br#"{"model":"demo-model","stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    sock.write_all(req.as_bytes()).unwrap();
    sock.write_all(body).unwrap();
    let mut sse = String::new();
    sock.read_to_string(&mut sse).unwrap();

    assert!(sse.starts_with("HTTP/1.1 200 OK"), "got: {sse}");
    assert!(sse.contains("text/event-stream"), "got: {sse}");
    assert!(sse.contains("hello "), "got: {sse}");
    assert!(sse.contains("mux!"), "got: {sse}");
    assert!(sse.contains("data: [DONE]"), "got: {sse}");
    assert!(
        !cancel_sink.cancelled.load(Ordering::SeqCst),
        "completed stream should disarm CancelGuard"
    );

    let _ = stop_tx.send(());
    drop(decode_task);
    drop(srv_handle);
    drop(mux_handle);
    rt.shutdown();
}

#[test]
fn response_stream_mux_aggregates_non_streaming_json_into_immediate() {
    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("gw-mux-json"))
        .build()
        .unwrap();
    let link = Link::new(LinkConfig {
        name: "gw-json-proc".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let gw_ep = link
        .endpoint("gw-ingress", EndpointOpts::default())
        .unwrap();
    let decode_ep = link
        .endpoint("decode-master", EndpointOpts::default())
        .unwrap();

    let (mux, mux_source) = ResponseStreamMux::new(link.clone(), gw_ep);
    let ingress = mux.ingress_return();
    let loop_handle = rt.loops().next().unwrap().clone();
    let mux_handle = loop_handle.attach(mux_source);

    let req_id = ReqId(701);
    let cancel_sink = Arc::new(FlagCancelSink {
        cancelled: AtomicBool::new(false),
    });
    let guard = CancelGuard::new(req_id, cancel_sink.clone());
    guard.mark_submitted();
    let waiter = mux.register(req_id, Surface::Chat, false);

    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let wait_task = loop_handle.spawn_local(move || async move {
        let resp = waiter.wait(guard).await;
        let _ = done_tx.send(resp);
    });

    // Open a non-streaming response stream and deliver JSON across multiple chunks.
    let target = Addr {
        peer: Peer::LOCAL,
        ep: EpId(ingress.ep_id),
    };
    let mut tx = decode_ep
        .open_stream(
            target,
            &RESPONSE_STREAM,
            ResponseHead {
                req_id,
                status_code: 200,
                content_type: "application/json".into(),
                is_stream: false,
            },
            StreamOpts::default(),
        )
        .unwrap();
    tx.send(EncodedChunk {
        output_tokens: None,
        generated_tokens: 0,
        failed: false,
        seq: 1,
        payload: br#"{"id":"chatcmpl-701","choices":["#.to_vec(),
        is_final: false,
    })
    .unwrap();
    tx.send(EncodedChunk {
        output_tokens: None,
        generated_tokens: 0,
        failed: false,
        seq: 2,
        payload: br#"{"message":{"content":"aggregated"}}]}"#.to_vec(),
        is_final: true,
    })
    .unwrap();
    tx.end().unwrap();

    let resp = done_rx.recv_timeout(Duration::from_secs(3)).unwrap();
    match resp {
        GatewayResponse::Immediate {
            status,
            content_type,
            body,
        } => {
            assert_eq!(status, 200);
            assert_eq!(content_type, "application/json");
            let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(parsed["id"], "chatcmpl-701");
            assert_eq!(parsed["choices"][0]["message"]["content"], "aggregated");
        }
        GatewayResponse::Stream { .. } => panic!("expected Immediate response for is_stream=false"),
    }
    assert!(
        !cancel_sink.cancelled.load(Ordering::SeqCst),
        "non-streaming immediate response must disarm CancelGuard"
    );

    drop(wait_task);
    drop(mux_handle);
    rt.shutdown();
}

#[test]
fn response_stream_mux_resolves_job_failed_immediately_with_protocol_error_json() {
    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("gw-mux-fail"))
        .build()
        .unwrap();
    let link = Link::new(LinkConfig {
        name: "gw-fail-proc".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let gw_ep = link
        .endpoint("gw-ingress", EndpointOpts::default())
        .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();

    let (mux, mux_source) = ResponseStreamMux::new(link.clone(), gw_ep);
    let ingress = mux.ingress_return();
    let loop_handle = rt.loops().next().unwrap().clone();
    let mux_handle = loop_handle.attach(mux_source);

    let req_id = ReqId(802);
    let cancel_sink = Arc::new(FlagCancelSink {
        cancelled: AtomicBool::new(false),
    });
    let guard = CancelGuard::new(req_id, cancel_sink.clone());
    guard.mark_submitted();
    let waiter = mux.register(req_id, Surface::Messages, true);

    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let wait_task = loop_handle.spawn_local(move || async move {
        let resp = waiter.wait(guard).await;
        let _ = done_tx.send(resp);
    });

    // Router emits JOB_FAILED without any RESPONSE_STREAM ever opening.
    let target = Addr {
        peer: Peer::LOCAL,
        ep: EpId(ingress.ep_id),
    };
    router_ep
        .send(
            target,
            &JOB_FAILED,
            JobFailedMsg {
                req_id,
                error: ApiError::overloaded("overloaded_error", "no healthy decode replicas"),
            },
            SendOpts::default(),
        )
        .unwrap();

    let resp = done_rx.recv_timeout(Duration::from_secs(3)).unwrap();
    match resp {
        GatewayResponse::Immediate {
            status,
            content_type,
            body,
        } => {
            assert_eq!(status, 503);
            assert_eq!(content_type, "application/json");
            let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(parsed["type"], "error");
            assert_eq!(parsed["error"]["type"], "overloaded_error");
            assert_eq!(parsed["error"]["message"], "no healthy decode replicas");
        }
        GatewayResponse::Stream { .. } => panic!("expected Immediate error on JOB_FAILED"),
    }
    assert!(
        !cancel_sink.cancelled.load(Ordering::SeqCst),
        "JOB_FAILED error response must disarm CancelGuard"
    );

    drop(wait_task);
    drop(mux_handle);
    rt.shutdown();
}

#[test]
fn router_bridge_locates_submits_cancels_and_drops_media_against_real_router_endpoint() {
    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("router-loop"))
        .add_loop(LoopConfig::thread("gateway-loop"))
        .build()
        .unwrap();
    let mut loops = rt.loops();
    let router_loop = loops.next().unwrap().clone();
    let gw_loop = loops.next().unwrap().clone();

    let link = Link::new(LinkConfig {
        name: "bridge-node".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let gw_ep = link.endpoint("gateway", EndpointOpts::default()).unwrap();
    let worker_ep = link
        .endpoint("preprocess", EndpointOpts::default())
        .unwrap();

    // Real RouterEndpoint running on `router_loop`.
    let router_svc = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );
    let router_handle =
        router_loop.attach(RouterSource::new(router_svc, Duration::from_millis(10)));

    // Real PreprocessWorker running on `router_loop` so we can verify DROP_MEDIA end-to-end.
    let pool = Pool::new(PoolConfig {
        threads: 1,
        lanes: vec![LaneConfig::new("request")],
        ..PoolConfig::default()
    })
    .unwrap();
    let lane = pool.lane("request").unwrap();
    let stash = Arc::new(MediaStash::new(1 << 20));
    let worker = PreprocessWorker::new(
        "bridge-node".into(),
        worker_ep,
        pool,
        lane,
        Arc::new(DummyPreprocessHandler),
        stash.clone(),
    );
    let worker_handle = router_loop.attach(PreprocessWorkerSource::new(
        worker,
        Duration::from_secs(60),
        Duration::ZERO,
    ));

    // Gateway ResponseStreamMux + RouterBridge sharing one Endpoint on `gw_loop`.
    let (mux, mux_source) = ResponseStreamMux::new(link.clone(), gw_ep);
    let mux_handle = gw_loop.attach(mux_source);
    let bridge = RouterBridge::new(mux.clone(), router_addr, Duration::from_secs(3));

    // Register a node with a PreprocessWorker on the real RouterEndpoint.
    let reg_bridge = bridge.clone();
    let (reg_tx, reg_rx) = std::sync::mpsc::channel();
    let reg_task = gw_loop.spawn_local(move || async move {
        let reply = reg_bridge
            .mux()
            .call(
                router_addr,
                &REGISTER_NODE,
                RegisterNodeReq {
                    proc_name: "bridge-node".into(),
                    control_ep: "node-ctrl".into(),
                    link_addr: None,
                    transport_peer_addr: String::new(),
                    host_mem_bytes: 8 << 30,
                    preprocess: Some(PreprocessWorkerInfo {
                        ep_name: "preprocess".into(),
                        models: vec!["demo-model".into()],
                        cpu_cores: 8,
                        stash_capacity_bytes: 1 << 20,
                    }),
                    host_pools: Vec::new(),
                    frontier_pools: Vec::new(),
                    replicas: Vec::new(),
                    node_id: None,
                    incarnation: keel_router::IncarnationId::default(),
                    assignment_generation: 0,
                },
                CallOpts::default(),
            )
            .await
            .unwrap();
        let _ = reg_tx.send(reply);
    });
    let reg_reply = reg_rx.recv_timeout(Duration::from_secs(3)).unwrap();
    drop(reg_task);

    // 1. Synchronous PreprocessLocator::select_worker against real RouterEndpoint.
    let located = bridge
        .select_worker(Some("demo-model"), 1024, false, None)
        .expect("expected RouterBridge::select_worker to locate preprocess worker");
    assert_eq!(located.proc_name, "bridge-node");
    assert_eq!(located.ep_name, "preprocess");

    // 2. Async RouterBridge::locate_preprocess against real RouterEndpoint.
    let loc_bridge = bridge.clone();
    let (loc_tx, loc_rx) = std::sync::mpsc::channel();
    let loc_task = gw_loop.spawn_local(move || async move {
        let reply = loc_bridge
            .locate_preprocess(LocatePreprocessReq {
                tier: Default::default(),
                model_id: Some("demo-model".into()),
                body_bytes: 2048,
                has_media_hint: true,
                affinity_key: Some(7),
                gateway_proc: "bridge-node".into(),
            })
            .await
            .unwrap();
        let _ = loc_tx.send(reply);
    });
    let loc_reply = loc_rx.recv_timeout(Duration::from_secs(3)).unwrap();
    drop(loc_task);
    assert_eq!(loc_reply.worker_node, reg_reply.node_id);
    assert_eq!(loc_reply.worker_proc, "bridge-node");
    assert_eq!(loc_reply.worker_ep, "preprocess");

    // 3. Async RouterBridge::submit_job + CancelSink cancellation reclaiming media via Router.
    let req_id = ReqId(903);
    let blob_id = stash
        .insert(req_id, [0x55; 16], Bytes::from_static(b"img-bytes"))
        .unwrap();
    assert_eq!(stash.used_bytes(), 9);

    let waiter = mux.register(req_id, Surface::Chat, true);
    assert_eq!(mux.pending_count(), 1);
    let guard = CancelGuard::new(req_id, Arc::new(bridge.clone()));

    let sub_bridge = bridge.clone();
    let ingress = bridge.ingress_return();
    let (sub_tx, sub_rx) = std::sync::mpsc::channel();
    let sub_task = gw_loop.spawn_local(move || async move {
        let reply = sub_bridge
            .submit_job(PreprocessedJob {
                trace_id: 0,
                tokenizer_id: None,
                usage_keys: Vec::new(),
                usage_seed: None,
                shared_page_keys: false,
                cache_domain: None,
                req_id,
                model_id: "demo-model".into(),
                tier: TierId::new("default"),
                priority: 0,
                tenant: b"tenant-a".to_vec(),
                billing: Default::default(),
                tokens: vec![1, 2, 3],
                page_keys: vec![PageKey(1)],
                media_spans: Vec::new(),
                media_blobs: vec![MediaBlobRef {
                    worker_proc: "bridge-node".into(),
                    worker_ep: String::new(),
                    worker_link_addr: None,
                    blob_id,
                    media_id: [0x55; 16],
                    compressed_bytes: 9,
                    target_width: 2,
                    target_height: 2,
                    grid_h: 1,
                    grid_w: 1,
                }],
                sampling: Default::default(),
                max_new_tokens: 16,
                stop_strings: Vec::new(),
                stream: true,
                include_usage: false,
                logprobs: None,
                envelope: env_for(Surface::Chat),
                engine_extra: Default::default(),
                output_init: Vec::new(),
                policy_meta: Vec::new(),
                ingress,
            })
            .await
            .unwrap();
        let _ = sub_tx.send(reply);
    });
    let sub_reply = sub_rx.recv_timeout(Duration::from_secs(3)).unwrap();
    drop(sub_task);
    assert!(sub_reply.accepted);
    assert_eq!(sub_reply.req_id, req_id);
    assert_eq!(sub_reply.queue_depth, 1);

    // Dropping the armed CancelGuard triggers RouterBridge::on_cancel -> unregister + CANCEL_JOB.
    guard.mark_submitted();
    drop(guard);
    assert_eq!(mux.pending_count(), 0);
    drop(waiter);

    // Router processes CANCEL_JOB and emits DROP_MEDIA to the PreprocessWorker, freeing stash.
    let deadline = Instant::now() + Duration::from_secs(3);
    while stash.used_bytes() > 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        stash.used_bytes(),
        0,
        "CANCEL_JOB from RouterBridge::CancelSink should clear queued job and drop media"
    );

    // 4. Direct RouterBridge::drop_media releases stashed blobs on PreprocessWorker.
    let req_id2 = ReqId(904);
    let blob_id2 = stash
        .insert(req_id2, [0x77; 16], Bytes::from_static(b"direct-drop"))
        .unwrap();
    assert_eq!(stash.used_bytes(), 11);
    bridge
        .drop_media("bridge-node", "preprocess", req_id2, vec![blob_id2])
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(3);
    while stash.used_bytes() > 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        stash.used_bytes(),
        0,
        "RouterBridge::drop_media should release stashed blob directly"
    );

    drop(mux_handle);
    drop(worker_handle);
    drop(router_handle);
    rt.shutdown();
}

#[test]
fn response_stream_mux_early_receiver_drop_aborts_upstream_stream_rx() {
    let link = Link::new(LinkConfig {
        name: "gw-abort-proc".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let gw_ep = link
        .endpoint("gw-ingress", EndpointOpts::default())
        .unwrap();
    let decode_ep = link
        .endpoint("decode-master", EndpointOpts::default())
        .unwrap();

    let (mux, mut mux_source) = ResponseStreamMux::new(link.clone(), gw_ep);
    let ingress = mux.ingress_return();

    let req_id = ReqId(905);
    let cancel_sink = Arc::new(FlagCancelSink {
        cancelled: AtomicBool::new(false),
    });
    let guard = CancelGuard::new(req_id, cancel_sink.clone());
    guard.mark_submitted();
    let waiter = mux.register(req_id, Surface::Chat, true);

    let target = Addr {
        peer: Peer::LOCAL,
        ep: EpId(ingress.ep_id),
    };
    let mut tx = decode_ep
        .open_stream(
            target,
            &RESPONSE_STREAM,
            ResponseHead {
                req_id,
                status_code: 200,
                content_type: "text/event-stream; charset=utf-8".into(),
                is_stream: true,
            },
            StreamOpts::default(),
        )
        .unwrap();

    // Drive synchronously via ResponseMuxSource::poll().
    assert!(mux_source.poll() >= 1);
    assert_eq!(mux.active_stream_count(), 1);

    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("gw-abort-wait"))
        .build()
        .unwrap();
    let (resp_tx, resp_rx) = std::sync::mpsc::channel();
    let wait_task = rt.loops().next().unwrap().spawn_local(move || async move {
        let _ = resp_tx.send(waiter.wait(guard).await);
    });
    let resp = resp_rx.recv_timeout(Duration::from_secs(3)).unwrap();
    drop(wait_task);

    // Drop the GatewayResponse::Stream early (simulating client disconnect).
    match resp {
        GatewayResponse::Stream {
            chunks,
            cancel_guard,
            ..
        } => {
            drop(chunks);
            drop(cancel_guard);
        }
        GatewayResponse::Immediate { .. } => panic!("expected Stream response"),
    }
    assert!(cancel_sink.cancelled.load(Ordering::SeqCst));

    // Next chunk pushed by Decode triggers StreamRx drop -> active_stream_count returns to 0
    // and subsequent StreamTx::send fails because the receiver closed the stream.
    let _ = tx.send(EncodedChunk {
        output_tokens: None,
        generated_tokens: 0,
        failed: false,
        seq: 1,
        payload: b"data: late\n\n".to_vec(),
        is_final: false,
    });
    let _ = mux_source.poll();
    assert_eq!(mux.active_stream_count(), 0);
    assert!(
        tx.send(EncodedChunk {
            output_tokens: None,
            generated_tokens: 0,
            failed: false,
            seq: 2,
            payload: b"data: after-close\n\n".to_vec(),
            is_final: false,
        })
        .is_err(),
        "expected upstream StreamTx::send to fail after StreamRx dropped"
    );

    rt.shutdown();
}

#[test]
fn response_mux_synthesizes_sse_error_when_decode_stream_aborts_mid_stream() {
    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("mux-abort-loop"))
        .build()
        .unwrap();
    let loop_handle = rt.loops().next().unwrap().clone();

    let link = Link::new(LinkConfig {
        name: "mux-abort-node".into(),
        ..Default::default()
    })
    .unwrap();
    let gw_ep = link
        .endpoint("gw-ingress", EndpointOpts::default())
        .unwrap();
    let decode_ep = link
        .endpoint("decode-node", EndpointOpts::default())
        .unwrap();

    let (mux, mux_source) = ResponseStreamMux::new(link.clone(), gw_ep);
    let ingress = mux.ingress_return();
    let mux_handle = loop_handle.attach(mux_source);

    let req_id = ReqId(77);
    let cancel_sink = Arc::new(FlagCancelSink {
        cancelled: AtomicBool::new(false),
    });
    let guard = CancelGuard::new(req_id, cancel_sink);
    guard.mark_submitted();
    let waiter = mux.register(req_id, Surface::Chat, true);

    let (resp_tx, resp_rx) = std::sync::mpsc::channel();
    let wait_task = loop_handle.spawn_local(move || async move {
        let resp = waiter.wait(guard).await;
        if let GatewayResponse::Stream {
            mut chunks,
            cancel_guard,
            ..
        } = resp
        {
            let mut collected = Vec::new();
            while let Some(c) = chunks.recv().await {
                let done = c.is_final;
                collected.push(c);
                if done {
                    break;
                }
            }
            cancel_guard.disarm();
            let _ = resp_tx.send(collected);
        }
    });

    let target = Addr {
        peer: Peer::LOCAL,
        ep: EpId(ingress.ep_id),
    };
    let mut tx = decode_ep
        .open_stream(
            target,
            &RESPONSE_STREAM,
            ResponseHead {
                req_id,
                status_code: 200,
                content_type: "text/event-stream; charset=utf-8".into(),
                is_stream: true,
            },
            StreamOpts::default(),
        )
        .unwrap();
    tx.send(EncodedChunk {
        output_tokens: None,
        generated_tokens: 0,
        failed: false,
        seq: 1,
        payload: b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n".to_vec(),
        is_final: false,
    })
    .unwrap();
    // Simulate Decode node crash by dropping `tx` without sending `is_final: true`.
    drop(tx);

    let chunks = resp_rx.recv_timeout(Duration::from_secs(3)).unwrap();
    assert_eq!(chunks.len(), 2);
    assert!(chunks[1].is_final);
    let err_sse = String::from_utf8(chunks[1].payload.clone()).unwrap();
    assert!(err_sse.contains("\"error\""));
    assert!(err_sse.contains("\"type\":\"server_error\""));
    assert!(err_sse.contains("data: [DONE]"));

    drop(wait_task);
    drop(mux_handle);
    rt.shutdown();
}

#[test]
fn http_server_returns_standard_405_and_413_json_errors() {
    struct DummyHandler;
    impl GatewayHandler for DummyHandler {
        fn models(&self) -> Vec<String> {
            vec!["m1".into()]
        }
        fn handle<'a>(&'a self, _req: HttpApiRequest) -> BoxFuture<'a, GatewayResponse> {
            Box::pin(async {
                GatewayResponse::Immediate {
                    status: 200,
                    content_type: "application/json".into(),
                    body: b"{}".to_vec(),
                }
            })
        }
    }

    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("http-err-loop"))
        .build()
        .unwrap();
    let loop_handle = rt.loops().next().unwrap().clone();

    let server = HttpServer::bind(HttpConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        max_body_bytes: 32,
        max_header_bytes: 4096,
        max_concurrent_requests: 16,
        ..HttpConfig::default()
    })
    .unwrap();
    let addr = server.local_addr();
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let _srv = loop_handle.spawn_local(move || async move {
        let _ = server
            .serve(
                Arc::new(DummyHandler),
                Box::pin(async move {
                    let _ = shutdown_rx.await;
                }),
            )
            .await;
    });

    // 1. Wrong HTTP method on valid route -> 405 Method Not Allowed (Anthropic format) + gateway-generated X-Request-Id.
    let mut s1 = TcpStream::connect(addr).unwrap();
    s1.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    s1.write_all(
        b"GET /v1/messages HTTP/1.1\r\nHost: localhost\r\nX-Request-Id: req-trace-123\r\nConnection: close\r\n\r\n",
    )
    .unwrap();
    let mut resp1 = String::new();
    s1.read_to_string(&mut resp1).unwrap();
    assert!(
        resp1.starts_with("HTTP/1.1 405 Method Not Allowed"),
        "{resp1}"
    );
    let id1 = resp1
        .lines()
        .find_map(|line| line.strip_prefix("X-Request-Id: "))
        .unwrap();
    assert_eq!(id1.len(), 32);
    assert!(
        id1.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    );
    assert!(
        resp1.contains("\"type\":\"invalid_request_error\""),
        "{resp1}"
    );

    // 2. Body exceeding max_body_bytes -> 413 Payload Too Large.
    let mut s2 = TcpStream::connect(addr).unwrap();
    s2.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    let big = "a".repeat(64);
    let req2 = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        big.len(),
        big
    );
    s2.write_all(req2.as_bytes()).unwrap();
    let mut resp2 = String::new();
    s2.read_to_string(&mut resp2).unwrap();
    assert!(
        resp2.starts_with("HTTP/1.1 413 Payload Too Large"),
        "{resp2}"
    );
    let id = resp2
        .lines()
        .find_map(|line| line.strip_prefix("X-Request-Id: "))
        .unwrap();
    assert_eq!(id.len(), 32);
    assert!(resp2.contains("\"code\":\"payload_too_large\""), "{resp2}");

    // Invalid request-line and header syntax must not be normalized into a valid request.
    for request in [
        &b"GET /health\r\nHost: localhost\r\nConnection: close\r\n\r\n"[..],
        &b"GET /health HTTP/2.0\r\nHost: localhost\r\nConnection: close\r\n\r\n"[..],
        &b"GET /health HTTP/1.1 extra\r\nHost: localhost\r\nConnection: close\r\n\r\n"[..],
        &b"GET /health HTTP/1.1\r\nConnection: close\r\n\r\n"[..],
        &b"GET /health HTTP/1.1\r\nHost: one.example\r\nHost: two.example\r\nConnection: close\r\n\r\n"[..],
        &b"GET /health HTTP/1.1\r\nContent-Length : 0\r\nConnection: close\r\n\r\n"[..],
        &b"GET /health HTTP/1.1\r\nmalformed-header\r\nConnection: close\r\n\r\n"[..],
    ] {
        let mut sock = TcpStream::connect(addr).unwrap();
        sock.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        sock.write_all(request).unwrap();
        let mut response = String::new();
        sock.read_to_string(&mut response).unwrap();
        assert!(
            response.starts_with("HTTP/1.1 400 Bad Request"),
            "malformed request was accepted: {response}"
        );
    }

    let _ = shutdown_tx.send(());
    rt.shutdown();
}

#[test]
fn http_server_rejects_control_bytes_in_cors_origin() {
    let result = HttpServer::bind(HttpConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        cors_allow_origin: Some("https://example.com\r\nX-Injected: yes".into()),
        ..HttpConfig::default()
    });
    assert!(result.is_err());
}

#[test]
fn http_server_returns_500_for_invalid_response_content_type() {
    struct BadContentTypeHandler;
    impl GatewayHandler for BadContentTypeHandler {
        fn models(&self) -> Vec<String> {
            vec![]
        }

        fn handle<'a>(&'a self, _req: HttpApiRequest) -> BoxFuture<'a, GatewayResponse> {
            Box::pin(async {
                GatewayResponse::Immediate {
                    status: 200,
                    content_type: "text/plain\r\nX-Injected: yes".into(),
                    body: b"body".to_vec(),
                }
            })
        }
    }

    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("http-invalid-response-header"))
        .build()
        .unwrap();
    let loop_handle = rt.loops().next().unwrap().clone();
    let server = HttpServer::bind(HttpConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        ..HttpConfig::default()
    })
    .unwrap();
    let addr = server.local_addr();
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let _srv = loop_handle.spawn_local(move || async move {
        let _ = server
            .serve(
                Arc::new(BadContentTypeHandler),
                Box::pin(async move {
                    let _ = shutdown_rx.await;
                }),
            )
            .await;
    });

    let mut sock = TcpStream::connect(addr).unwrap();
    sock.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    sock.write_all(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
    )
    .unwrap();
    let mut response = String::new();
    sock.read_to_string(&mut response).unwrap();
    assert!(
        response.starts_with("HTTP/1.1 500 Internal Server Error"),
        "{response}"
    );
    assert!(!response.contains("X-Injected"));

    let _ = shutdown_tx.send(());
    rt.shutdown();
}

#[test]
fn http_client_disconnect_while_awaiting_handler_triggers_cancel_guard() {
    struct BlockingHandler {
        ids: ReqIdGenerator,
        cancel_sink: Arc<FlagCancelSink>,
        entered_tx: std::sync::Mutex<Option<std::sync::mpsc::Sender<()>>>,
    }

    impl GatewayHandler for BlockingHandler {
        fn models(&self) -> Vec<String> {
            vec!["demo-model".into()]
        }

        fn handle<'a>(&'a self, _req: HttpApiRequest) -> BoxFuture<'a, GatewayResponse> {
            Box::pin(async move {
                let req_id = self.ids.next();
                let _guard = CancelGuard::new(req_id, self.cancel_sink.clone());
                if let Some(tx) = self.entered_tx.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                let (_never_tx, never_rx) = oneshot::channel::<()>();
                let _ = never_rx.await;
                GatewayResponse::Immediate {
                    status: 200,
                    content_type: "application/json".into(),
                    body: b"{}".to_vec(),
                }
            })
        }
    }

    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("gw-wait-disconnect"))
        .build()
        .unwrap();
    let server = HttpServer::bind(HttpConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        ..HttpConfig::default()
    })
    .unwrap();
    let addr = server.local_addr();
    let cancel_sink = Arc::new(FlagCancelSink {
        cancelled: AtomicBool::new(false),
    });
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let handler = Arc::new(BlockingHandler {
        ids: ReqIdGenerator::new(9),
        cancel_sink: cancel_sink.clone(),
        entered_tx: std::sync::Mutex::new(Some(entered_tx)),
    });
    let (stop_tx, stop_rx) = oneshot::channel::<()>();

    let srv_handle = rt.loops().next().unwrap().spawn_local(move || async move {
        let _ = server
            .serve(
                handler,
                Box::pin(async move {
                    let _ = stop_rx.await;
                }),
            )
            .await;
    });

    {
        let mut sock = TcpStream::connect(addr).unwrap();
        let body = br#"{"model":"demo-model","messages":[{"role":"user","content":"hi"}]}"#;
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        sock.write_all(req.as_bytes()).unwrap();
        sock.write_all(body).unwrap();
        // Wait until the handler future is actively waiting, then close TCP abruptly.
        entered_rx.recv_timeout(Duration::from_secs(3)).unwrap();
    }

    let deadline = Instant::now() + Duration::from_secs(3);
    while !cancel_sink.cancelled.load(Ordering::SeqCst) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(
        cancel_sink.cancelled.load(Ordering::SeqCst),
        "expected CancelGuard to fire immediately when client disconnects during handler wait"
    );

    let _ = stop_tx.send(());
    drop(srv_handle);
    rt.shutdown();
}

#[test]
fn http_server_handles_invalid_content_length_400_chunked_413_and_expect_100_continue() {
    struct EchoHandler;
    impl GatewayHandler for EchoHandler {
        fn models(&self) -> Vec<String> {
            vec!["m1".into()]
        }
        fn handle<'a>(&'a self, req: HttpApiRequest) -> BoxFuture<'a, GatewayResponse> {
            Box::pin(async move {
                GatewayResponse::Immediate {
                    status: 200,
                    content_type: "application/json".into(),
                    body: req.body,
                }
            })
        }
    }

    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("http-proto-loop"))
        .build()
        .unwrap();
    let loop_handle = rt.loops().next().unwrap().clone();

    let server = HttpServer::bind(HttpConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        max_body_bytes: 32,
        ..HttpConfig::default()
    })
    .unwrap();
    let addr = server.local_addr();
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let srv_handle = loop_handle.spawn_local(move || async move {
        let _ = server
            .serve(
                Arc::new(EchoHandler),
                Box::pin(async move {
                    let _ = shutdown_rx.await;
                }),
            )
            .await;
    });

    // 1. Non-numeric Content-Length -> 400 Bad Request JSON error.
    let mut s1 = TcpStream::connect(addr).unwrap();
    s1.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    s1.write_all(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: abc\r\nConnection: close\r\n\r\n",
    )
    .unwrap();
    let mut resp1 = String::new();
    s1.read_to_string(&mut resp1).unwrap();
    assert!(resp1.starts_with("HTTP/1.1 400 Bad Request"), "{resp1}");
    assert!(
        resp1.contains("\"code\":\"invalid_http_request\""),
        "{resp1}"
    );

    // 2. Chunked body exceeding max_body_bytes -> 413 Payload Too Large.
    let mut s2 = TcpStream::connect(addr).unwrap();
    s2.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    s2.write_all(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n40\r\n",
    )
    .unwrap();
    let mut resp2 = String::new();
    s2.read_to_string(&mut resp2).unwrap();
    assert!(
        resp2.starts_with("HTTP/1.1 413 Payload Too Large"),
        "{resp2}"
    );
    let id = resp2
        .lines()
        .find_map(|line| line.strip_prefix("X-Request-Id: "))
        .unwrap();
    assert_eq!(id.len(), 32);

    // 3. Expect: 100-continue with valid Content-Length receives 100 Continue before body upload.
    let mut s3 = TcpStream::connect(addr).unwrap();
    s3.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    let payload = br#"{"hello":123}"#;
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nExpect: 100-Continue\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    s3.write_all(head.as_bytes()).unwrap();
    let mut interim = Vec::new();
    let mut tmp = [0u8; 64];
    while !interim.windows(4).any(|w| w == b"\r\n\r\n") {
        let n = s3.read(&mut tmp).unwrap();
        assert!(n > 0, "unexpected EOF waiting for 100 Continue");
        interim.extend_from_slice(&tmp[..n]);
    }
    assert_eq!(
        std::str::from_utf8(&interim).unwrap(),
        "HTTP/1.1 100 Continue\r\n\r\n"
    );
    s3.write_all(payload).unwrap();
    let mut resp3 = String::new();
    s3.read_to_string(&mut resp3).unwrap();
    assert!(resp3.starts_with("HTTP/1.1 200 OK"), "{resp3}");
    assert!(resp3.ends_with(r#"{"hello":123}"#), "{resp3}");

    // 4. Expect: 100-continue with Content-Length > max_body_bytes gets 413 directly without 100 Continue.
    let mut s4 = TcpStream::connect(addr).unwrap();
    s4.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    s4.write_all(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nContent-Length: 999\r\nConnection: close\r\n\r\n",
    )
    .unwrap();
    let mut resp4 = String::new();
    s4.read_to_string(&mut resp4).unwrap();
    assert!(
        resp4.starts_with("HTTP/1.1 413 Payload Too Large"),
        "{resp4}"
    );
    assert!(!resp4.contains("100 Continue"), "{resp4}");

    let _ = shutdown_tx.send(());
    drop(srv_handle);
    rt.shutdown();
}

#[test]
fn http_stream_truncation_without_final_chunk_omits_zero_terminator() {
    struct TruncatingStreamHandler {
        ids: ReqIdGenerator,
        cancel_sink: Arc<FlagCancelSink>,
    }

    impl GatewayHandler for TruncatingStreamHandler {
        fn models(&self) -> Vec<String> {
            vec!["m1".into()]
        }
        fn handle<'a>(&'a self, _req: HttpApiRequest) -> BoxFuture<'a, GatewayResponse> {
            Box::pin(async move {
                let req_id = self.ids.next();
                let guard = CancelGuard::new(req_id, self.cancel_sink.clone());
                guard.mark_submitted();
                let (tx, rx) = mpsc::bounded(4);
                drop(spawn_local(async move {
                    let _ = tx
                        .send(EncodedChunk {
                            output_tokens: None,
                            generated_tokens: 0,
                            failed: false,
                            seq: 1,
                            payload: b"data: partial\n\n".to_vec(),
                            is_final: false,
                        })
                        .await;
                    // Drop sender without sending `is_final: true` to simulate abnormal upstream abort.
                }));
                GatewayResponse::Stream {
                    status: 200,
                    content_type: "text/event-stream; charset=utf-8".into(),
                    chunks: rx,
                    cancel_guard: guard,
                }
            })
        }
    }

    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("http-trunc-loop"))
        .build()
        .unwrap();
    let server = HttpServer::bind(HttpConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        ..HttpConfig::default()
    })
    .unwrap();
    let addr = server.local_addr();
    let cancel_sink = Arc::new(FlagCancelSink {
        cancelled: AtomicBool::new(false),
    });
    let handler = Arc::new(TruncatingStreamHandler {
        ids: ReqIdGenerator::new(10),
        cancel_sink: cancel_sink.clone(),
    });
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let srv_handle = rt.loops().next().unwrap().spawn_local(move || async move {
        let _ = server
            .serve(
                handler,
                Box::pin(async move {
                    let _ = stop_rx.await;
                }),
            )
            .await;
    });

    let mut sock = TcpStream::connect(addr).unwrap();
    sock.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    sock.write_all(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: keep-alive\r\n\r\n{}",
    )
    .unwrap();
    let mut raw = String::new();
    sock.read_to_string(&mut raw).unwrap();
    assert!(raw.starts_with("HTTP/1.1 200 OK"), "{raw}");
    assert!(raw.contains("data: partial\n\n"), "{raw}");
    assert!(
        !raw.ends_with("0\r\n\r\n"),
        "truncated stream must not emit chunked zero terminator: {raw:?}"
    );
    assert!(
        cancel_sink.cancelled.load(Ordering::SeqCst),
        "truncated stream must leave CancelGuard armed"
    );

    let _ = stop_tx.send(());
    drop(srv_handle);
    rt.shutdown();
}

#[test]
fn response_mux_forwards_job_failed_to_active_streaming_and_buffered_requests() {
    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("mux-job-failed-active"))
        .build()
        .unwrap();
    let loop_handle = rt.loops().next().unwrap().clone();

    let link = Link::new(LinkConfig {
        name: "mux-fail-active-node".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let gw_ep = link
        .endpoint("gw-ingress", EndpointOpts::default())
        .unwrap();
    let decode_ep = link
        .endpoint("decode-node", EndpointOpts::default())
        .unwrap();
    let router_ep = link
        .endpoint("router-node", EndpointOpts::default())
        .unwrap();

    let (mux, mux_source) = ResponseStreamMux::new(link.clone(), gw_ep);
    let ingress = mux.ingress_return();
    let mux_handle = loop_handle.attach(mux_source);
    let target = Addr {
        peer: Peer::LOCAL,
        ep: EpId(ingress.ep_id),
    };

    // 1. Streaming request already opened -> JOB_FAILED injects Anthropic SSE error frame.
    let stream_req = ReqId(8801);
    let sink1 = Arc::new(FlagCancelSink {
        cancelled: AtomicBool::new(false),
    });
    let guard1 = CancelGuard::new(stream_req, sink1);
    let waiter1 = mux.register(stream_req, Surface::Messages, true);
    let (stream_tx, stream_rx) = std::sync::mpsc::channel();
    let t1 = loop_handle.spawn_local(move || async move {
        let resp = waiter1.wait(guard1).await;
        if let GatewayResponse::Stream {
            mut chunks,
            cancel_guard,
            ..
        } = resp
        {
            let mut out = Vec::new();
            while let Some(c) = chunks.recv().await {
                let done = c.is_final;
                out.push(c);
                if done {
                    break;
                }
            }
            cancel_guard.disarm();
            let _ = stream_tx.send(out);
        }
    });

    let mut dtx1 = decode_ep
        .open_stream(
            target,
            &RESPONSE_STREAM,
            ResponseHead {
                req_id: stream_req,
                status_code: 200,
                content_type: "text/event-stream; charset=utf-8".into(),
                is_stream: true,
            },
            StreamOpts::default(),
        )
        .unwrap();
    dtx1.send(EncodedChunk {
        output_tokens: None,
        generated_tokens: 0,
        failed: false,
        seq: 1,
        payload: b"event: content_block_delta\ndata: {}\n\n".to_vec(),
        is_final: false,
    })
    .unwrap();

    // Wait until mux transitions the request from pending to active stream before sending JOB_FAILED.
    let deadline = Instant::now() + Duration::from_secs(3);
    while mux.active_stream_count() < 1 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    router_ep
        .send(
            target,
            &JOB_FAILED,
            JobFailedMsg {
                req_id: stream_req,
                error: ApiError::upstream("decode_crashed", "decode worker exited"),
            },
            SendOpts::default(),
        )
        .unwrap();

    let chunks = stream_rx.recv_timeout(Duration::from_secs(3)).unwrap();
    assert_eq!(chunks.len(), 2);
    assert!(chunks[1].is_final);
    let err_sse = String::from_utf8(chunks[1].payload.clone()).unwrap();
    assert!(err_sse.starts_with("event: error\ndata: "), "{err_sse}");
    assert!(err_sse.contains("decode worker exited"), "{err_sse}");
    drop(dtx1);

    // 2. Buffered request already opened -> JOB_FAILED resolves immediately with error JSON.
    let buf_req = ReqId(8802);
    let sink2 = Arc::new(FlagCancelSink {
        cancelled: AtomicBool::new(false),
    });
    let guard2 = CancelGuard::new(buf_req, sink2);
    let waiter2 = mux.register(buf_req, Surface::Chat, false);
    let (buf_tx, buf_rx) = std::sync::mpsc::channel();
    let t2 = loop_handle.spawn_local(move || async move {
        let _ = buf_tx.send(waiter2.wait(guard2).await);
    });

    let mut dtx2 = decode_ep
        .open_stream(
            target,
            &RESPONSE_STREAM,
            ResponseHead {
                req_id: buf_req,
                status_code: 200,
                content_type: "application/json".into(),
                is_stream: false,
            },
            StreamOpts::default(),
        )
        .unwrap();
    dtx2.send(EncodedChunk {
        output_tokens: None,
        generated_tokens: 0,
        failed: false,
        seq: 1,
        payload: b"{\"partial\":".to_vec(),
        is_final: false,
    })
    .unwrap();

    let deadline = Instant::now() + Duration::from_secs(3);
    while mux.active_stream_count() < 1 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    router_ep
        .send(
            target,
            &JOB_FAILED,
            JobFailedMsg {
                req_id: buf_req,
                error: ApiError::unavailable("replica_lost", "decode replica disconnected"),
            },
            SendOpts::default(),
        )
        .unwrap();

    match buf_rx.recv_timeout(Duration::from_secs(3)).unwrap() {
        GatewayResponse::Immediate { status, body, .. } => {
            assert_eq!(status, 503);
            let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(parsed["error"]["code"], "replica_lost");
        }
        GatewayResponse::Stream { .. } => panic!("expected Immediate error for buffered stream"),
    }
    drop(dtx2);

    drop(t1);
    drop(t2);
    drop(mux_handle);
    rt.shutdown();
}

#[test]
fn router_bridge_worker_cache_ttl_and_invalidation() {
    use keel_router::NodeId;
    use keel_router::wire::{LOCATE_PREPROCESS, LocatePreprocessReply};
    use std::sync::atomic::AtomicUsize;

    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("bridge-cache-gw"))
        .build()
        .unwrap();
    let gw_loop = rt.loops().next().unwrap().clone();

    let link = Link::new(LinkConfig {
        name: "bridge-cache-node".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let mut router_ep = link
        .endpoint("mock-router", EndpointOpts::default())
        .unwrap();
    let router_addr = router_ep.addr();
    let gw_ep = link
        .endpoint("gw-ingress", EndpointOpts::default())
        .unwrap();

    let calls = Arc::new(AtomicUsize::new(0));
    let stop_router = Arc::new(AtomicBool::new(false));
    let router_calls = calls.clone();
    let router_stop = stop_router.clone();
    let router_thread = std::thread::spawn(move || {
        while !router_stop.load(Ordering::Acquire) {
            if let Some(Incoming::Request(req)) = router_ep.poll() {
                if req.method() == LOCATE_PREPROCESS.id()
                    && let Ok((_input, resp)) = req.take(&LOCATE_PREPROCESS)
                {
                    let n = router_calls.fetch_add(1, Ordering::SeqCst) + 1;
                    let _ = resp.reply(LocatePreprocessReply {
                        worker_node: NodeId(n as u32),
                        worker_proc: format!("worker-{n}"),
                        worker_ep: "preprocess".into(),
                        worker_link_addr: None,
                    });
                }
            } else {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    });

    let (mux, mux_source) = ResponseStreamMux::new(link.clone(), gw_ep);
    let mux_handle = gw_loop.attach(mux_source);
    let bridge = RouterBridge::new(mux, router_addr, Duration::from_secs(2))
        .with_worker_cache_ttl(Duration::from_millis(40));

    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let test_bridge = bridge.clone();
    let task = gw_loop.spawn_local(move || async move {
        // 1. Initial async lookup populates cache.
        let w1 = test_bridge
            .locate_worker(Some("m1"), 64, false, None)
            .await
            .expect("first worker");
        assert_eq!(w1.proc_name, "worker-1");

        // 2. Immediate second lookup on loop hits cache (no new RPC).
        let w2 = test_bridge
            .locate_worker(Some("m1"), 64, false, None)
            .await
            .expect("cached worker");
        assert_eq!(w2.proc_name, "worker-1");

        // 3. Explicit invalidation forces a fresh RPC.
        test_bridge.invalidate_cached_worker(Some("m1"));
        let w3 = test_bridge
            .locate_worker(Some("m1"), 64, false, None)
            .await
            .expect("re-queried worker");
        assert_eq!(w3.proc_name, "worker-2");

        // 4. Waiting past TTL expires cache and triggers a fresh RPC.
        keel_runtime::sleep(Duration::from_millis(55)).await;
        let w4 = test_bridge
            .locate_worker(Some("m1"), 64, false, None)
            .await
            .expect("ttl-refreshed worker");
        assert_eq!(w4.proc_name, "worker-3");

        let _ = done_tx.send(());
    });

    done_rx.recv_timeout(Duration::from_secs(3)).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 3);

    stop_router.store(true, Ordering::Release);
    router_thread.join().unwrap();
    drop(task);
    drop(mux_handle);
    rt.shutdown();
}

#[test]
fn response_encoder_chat_stream_preserves_role_when_reasoning_excluded() {
    let mut env = env_for(Surface::Chat);
    env.reasoning_exclude = Some(true);
    let mut enc = ResponseEncoder::new(ResponseTarget {
        req_id: 42,
        model: "m1".into(),
        envelope: env,
        stream: true,
        include_usage: false,
        prompt_usage: ResponsePromptUsage {
            prompt_tokens: 5,
            cached_tokens: 0,
        },
        created_at: Some(1_700_000_000),
    });

    let frames = enc.push(&[
        StreamEvent::Output(OutputEvent::Reasoning("hidden thoughts".into())),
        StreamEvent::Output(OutputEvent::Content("visible reply".into())),
        StreamEvent::Finish(FinishReason::Eos),
    ]);
    assert_eq!(frames.len(), 2);
    let first_str = std::str::from_utf8(&frames[0].payload).unwrap();
    assert!(!first_str.contains("hidden thoughts"));
    assert!(!first_str.contains("reasoning_content"));
    let first_json: serde_json::Value =
        serde_json::from_str(first_str.strip_prefix("data: ").unwrap().trim()).unwrap();
    assert_eq!(first_json["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(
        first_json["choices"][0]["delta"]["content"],
        "visible reply"
    );
}

#[test]
fn preprocess_worker_passes_worker_ep_and_meta_and_stash_rejects_after_cancel() {
    struct EpAndMetaHandler;

    impl PreprocessHandler for EpAndMetaHandler {
        fn preprocess(
            &self,
            _input: PreprocessInput,
            _stash: &MediaStash,
            _worker_proc: &str,
        ) -> Result<PreprocessOutcome, PreprocessError> {
            panic!("PreprocessWorker should invoke preprocess_with_ep");
        }

        fn preprocess_with_ep(
            &self,
            input: PreprocessInput,
            stash: &MediaStash,
            worker_proc: &str,
            worker_ep: &str,
        ) -> Result<PreprocessOutcome, PreprocessError> {
            assert_eq!(worker_ep, "custom-prep-ep");
            let media_id = [0xcd; 16];
            let blob_id = stash.insert_with_meta(
                input.req_id,
                media_id,
                Bytes::from_static(b"raw-image"),
                b"meta-v1".to_vec(),
            )?;
            Ok(PreprocessOutcome::Job(Box::new(PreprocessedJob {
                trace_id: 0,
                tokenizer_id: None,
                usage_keys: Vec::new(),
                usage_seed: None,
                shared_page_keys: false,
                cache_domain: None,
                req_id: input.req_id,
                model_id: "demo-model".into(),
                tier: input.tier,
                priority: input.priority,
                tenant: input.tenant,
                billing: input.billing,
                tokens: vec![10, 20],
                page_keys: vec![PageKey(7)],
                media_spans: Vec::new(),
                media_blobs: vec![MediaBlobRef {
                    worker_proc: worker_proc.to_string(),
                    worker_ep: worker_ep.to_string(),
                    worker_link_addr: None,
                    blob_id,
                    media_id,
                    compressed_bytes: 9,
                    target_width: 2,
                    target_height: 2,
                    grid_h: 1,
                    grid_w: 1,
                }],
                sampling: Default::default(),
                max_new_tokens: 4,
                stop_strings: Vec::new(),
                stream: false,
                include_usage: false,
                logprobs: None,
                envelope: env_for(input.surface),
                engine_extra: Default::default(),
                output_init: Vec::new(),
                policy_meta: Vec::new(),
                ingress: input.ingress,
            })))
        }

        fn decode_media(
            &self,
            _media_id: [u8; 16],
            _compressed: &[u8],
            _req: &DecodeMediaReq,
        ) -> Result<DecodeMediaReply, PreprocessError> {
            panic!("PreprocessWorker should invoke decode_media_with_meta");
        }

        fn decode_media_with_meta(
            &self,
            media_id: [u8; 16],
            compressed: &[u8],
            meta: &[u8],
            req: &DecodeMediaReq,
        ) -> Result<DecodeMediaReply, PreprocessError> {
            assert_eq!(compressed, b"raw-image");
            assert_eq!(meta, b"meta-v1");
            Ok(DecodeMediaReply {
                media_id,
                width: req.target_width,
                height: req.target_height,
                grid_h: req.grid_h,
                grid_w: req.grid_w,
                rgb8: vec![42u8; (req.target_width * req.target_height * 3) as usize],
            })
        }
    }

    // 1. Verify worker_ep and stash metadata propagation through PreprocessWorker.
    let link = Link::new(LinkConfig {
        name: "ep-meta-node".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let worker_ep = link
        .endpoint("custom-prep-ep", EndpointOpts::default())
        .unwrap();
    let mut gw_ep = link.endpoint("gw", EndpointOpts::default()).unwrap();

    let pool = Pool::new(PoolConfig {
        threads: 1,
        lanes: vec![LaneConfig::new("request")],
        ..PoolConfig::default()
    })
    .unwrap();
    let lane = pool.lane("request").unwrap();
    let stash = Arc::new(MediaStash::new(1 << 20));
    let mut worker = PreprocessWorker::new(
        "ep-meta-node".into(),
        worker_ep,
        pool,
        lane,
        Arc::new(EpAndMetaHandler),
        stash.clone(),
    );
    assert_eq!(worker.ep_name(), "custom-prep-ep");

    let target = WorkerTarget {
        proc_name: "ep-meta-node".into(),
        ep_name: "custom-prep-ep".into(),
    };
    let client = PreprocessClient::new(link.clone(), Duration::from_secs(3));
    let call_id = client
        .submit(
            &gw_ep,
            &target,
            PreprocessInput {
                trace_id: 0,
                key_hints: Default::default(),
                req_id: ReqId(501),
                surface: Surface::Chat,
                headers: Vec::new(),
                body: b"{}".to_vec(),
                tier: TierId::new("default"),
                priority: 0,
                tenant: Vec::new(),
                billing: Default::default(),
                ingress: IngressReturn {
                    proc_name: "ep-meta-node".into(),
                    ep_id: 1,
                    link_addr: None,
                },
            },
        )
        .unwrap();

    let deadline = Instant::now() + Duration::from_secs(3);
    let job = loop {
        worker.poll();
        if let Some(Incoming::Reply { call, result }) = gw_ep.poll() {
            assert_eq!(call, call_id);
            match result.unwrap().take(&RUN_PREPROCESS).unwrap().unwrap() {
                PreprocessOutcome::Job(j) => break *j,
                other => panic!("unexpected outcome {other:?}"),
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for preprocess"
        );
        std::thread::sleep(Duration::from_millis(2));
    };
    assert_eq!(job.media_blobs[0].worker_ep, "custom-prep-ep");

    let blob = &job.media_blobs[0];
    let dec_call = gw_ep
        .call(
            target.resolve_addr(&link),
            &DECODE_MEDIA,
            DecodeMediaReq {
                req_id: ReqId(501),
                blob_id: blob.blob_id,
                target_width: blob.target_width,
                target_height: blob.target_height,
                grid_h: blob.grid_h,
                grid_w: blob.grid_w,
            },
            CallOpts::default(),
        )
        .unwrap();
    let decoded = loop {
        worker.poll();
        if let Some(Incoming::Reply { call, result }) = gw_ep.poll() {
            assert_eq!(call, dec_call);
            break result.unwrap().take(&DECODE_MEDIA).unwrap().unwrap();
        }
        assert!(Instant::now() < deadline, "timed out waiting for decode");
        std::thread::sleep(Duration::from_millis(2));
    };
    assert_eq!(decoded.rgb8, vec![42u8; 12]);

    // 2. Verify MediaStash::mark_cancelled removes existing blobs and blocks subsequent inserts.
    let cancel_req = ReqId(999);
    let b1 = stash
        .insert_with_meta(
            cancel_req,
            [0x11; 16],
            Bytes::from_static(b"12345"),
            vec![1],
        )
        .unwrap();
    assert!(stash.get_with_meta(b1).is_some());
    let used_before = stash.used_bytes();
    assert!(used_before >= 5);

    stash.mark_cancelled(cancel_req);
    assert!(stash.get_with_meta(b1).is_none());
    assert_eq!(stash.used_bytes(), used_before - 5);

    let err = stash
        .insert_with_meta(
            cancel_req,
            [0x22; 16],
            Bytes::from_static(b"orphan"),
            vec![2],
        )
        .unwrap_err();
    assert_eq!(err.code, "cancelled");
    assert_eq!(stash.used_bytes(), used_before - 5);

    // Sweeping with zero TTL clears the cancellation tombstone.
    let _ = stash.sweep_expired(Duration::ZERO);
    let b2 = stash
        .insert_with_meta(cancel_req, [0x33; 16], Bytes::from_static(b"ok"), vec![3])
        .unwrap();
    assert!(stash.get_with_meta(b2).is_some());
}

#[test]
fn response_mux_wakes_pending_waiters_on_router_peer_disconnect() {
    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("gw-router-down"))
        .build()
        .unwrap();
    let loop_handle = rt.loops().next().unwrap().clone();

    let router_link = Link::new(LinkConfig {
        name: "router-peer".into(),
        listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
        heartbeat: Duration::from_millis(100),
        session_timeout: Duration::from_millis(500),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_listen = router_link.local_addr().unwrap();
    let _router_ep = router_link
        .endpoint("router", EndpointOpts::default())
        .unwrap();

    let gw_link = Link::new_runtime(LinkConfig {
        name: "gw-peer".into(),
        heartbeat: Duration::from_millis(100),
        session_timeout: Duration::from_millis(500),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_peer = gw_link
        .dial(DialSpec {
            name: "router-peer".into(),
            addr: router_listen,
            retry: Retry::Never,
        })
        .unwrap();
    let gw_ep = gw_link
        .endpoint("gw-ingress", EndpointOpts::default())
        .unwrap();

    let gw_link_src = loop_handle.attach(
        gw_link
            .runtime_source(|_, _| keel_runtime::Flow::Idle)
            .unwrap(),
    );
    let (mux, mux_source) = ResponseStreamMux::new(gw_link.clone(), gw_ep);
    let mux_handle = loop_handle.attach(mux_source);
    let _bridge = RouterBridge::new(
        mux.clone(),
        Addr {
            peer: router_peer,
            ep: EpId::of("router"),
        },
        Duration::from_secs(3),
    );

    // Drive router_link until the TCP session is established.
    let deadline = Instant::now() + Duration::from_secs(3);
    while gw_link.session(router_peer).is_none() {
        router_link.poll();
        assert!(Instant::now() < deadline, "session did not come up");
        std::thread::sleep(Duration::from_millis(5));
    }

    let req_id = ReqId(4001);
    let cancel_sink = Arc::new(FlagCancelSink {
        cancelled: AtomicBool::new(false),
    });
    let guard = CancelGuard::new(req_id, cancel_sink);
    guard.mark_submitted();
    let waiter = mux.register(req_id, Surface::Chat, true);

    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let wait_task = loop_handle.spawn_local(move || async move {
        let _ = done_tx.send(waiter.wait(guard).await);
    });

    // Simulate Router crash by closing its Link.
    router_link.close();

    match done_rx.recv_timeout(Duration::from_secs(3)).unwrap() {
        GatewayResponse::Immediate { status, body, .. } => {
            assert_eq!(status, 502);
            let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(v["error"]["code"], "router_disconnected");
        }
        GatewayResponse::Stream { .. } => {
            panic!("expected 502 Immediate error on router disconnect")
        }
    }

    drop(wait_task);
    drop(mux_handle);
    drop(gw_link_src);
    rt.shutdown();
}

#[test]
fn response_mux_buffered_stream_truncation_returns_502_not_200() {
    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("gw-buf-trunc"))
        .build()
        .unwrap();
    let loop_handle = rt.loops().next().unwrap().clone();

    let link = Link::new(LinkConfig {
        name: "gw-buf-trunc-node".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let gw_ep = link
        .endpoint("gw-ingress", EndpointOpts::default())
        .unwrap();
    let decode_ep = link.endpoint("decode", EndpointOpts::default()).unwrap();

    let (mux, mux_source) = ResponseStreamMux::new(link.clone(), gw_ep);
    let ingress = mux.ingress_return();
    let mux_handle = loop_handle.attach(mux_source);

    let req_id = ReqId(4002);
    let guard = CancelGuard::new(
        req_id,
        Arc::new(FlagCancelSink {
            cancelled: AtomicBool::new(false),
        }),
    );
    let waiter = mux.register(req_id, Surface::Chat, false);

    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let wait_task = loop_handle.spawn_local(move || async move {
        let _ = done_tx.send(waiter.wait(guard).await);
    });

    let mut tx = decode_ep
        .open_stream(
            Addr {
                peer: Peer::LOCAL,
                ep: EpId(ingress.ep_id),
            },
            &RESPONSE_STREAM,
            ResponseHead {
                req_id,
                status_code: 200,
                content_type: "application/json".into(),
                is_stream: false,
            },
            StreamOpts::default(),
        )
        .unwrap();
    tx.send(EncodedChunk {
        output_tokens: None,
        generated_tokens: 0,
        failed: false,
        seq: 1,
        payload: br#"{"choices":[{"message":"partial"#.to_vec(),
        is_final: false,
    })
    .unwrap();
    // Close cleanly without ever sending `is_final: true`.
    tx.end().unwrap();

    match done_rx.recv_timeout(Duration::from_secs(3)).unwrap() {
        GatewayResponse::Immediate { status, body, .. } => {
            assert_eq!(status, 502);
            let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(v["error"]["code"], "upstream_stream_truncated");
        }
        GatewayResponse::Stream { .. } => {
            panic!("expected 502 Immediate error on truncated buffered stream")
        }
    }

    drop(wait_task);
    drop(mux_handle);
    rt.shutdown();
}

#[test]
fn response_mux_enforces_overflow_cap_and_cancels_slow_stream() {
    let link = Link::new(LinkConfig {
        name: "gw-overflow-node".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let gw_ep = link
        .endpoint("gw-ingress", EndpointOpts::default())
        .unwrap();
    let decode_ep = link.endpoint("decode", EndpointOpts::default()).unwrap();

    let (mux, mut mux_source) = ResponseStreamMux::with_channel_capacity(link.clone(), gw_ep, 2);
    let mux = mux.with_overflow_limits(3, 1024);
    let ingress = mux.ingress_return();

    let req_id = ReqId(4003);
    let _waiter = mux.register(req_id, Surface::Chat, true);
    let mut tx = decode_ep
        .open_stream(
            Addr {
                peer: Peer::LOCAL,
                ep: EpId(ingress.ep_id),
            },
            &RESPONSE_STREAM,
            ResponseHead {
                req_id,
                status_code: 200,
                content_type: "text/event-stream; charset=utf-8".into(),
                is_stream: true,
            },
            StreamOpts::default(),
        )
        .unwrap();
    mux_source.poll();
    assert_eq!(mux.active_stream_count(), 1);

    // Send 2 (channel cap) + 3 (overflow cap) + 1 (exceeds overflow cap) without consuming.
    for seq in 1..=6u64 {
        let _ = tx.send(EncodedChunk {
            output_tokens: None,
            generated_tokens: 0,
            failed: false,
            seq,
            payload: b"chunk".to_vec(),
            is_final: false,
        });
    }
    mux_source.poll();
    assert_eq!(
        mux.active_stream_count(),
        0,
        "exceeding overflow cap must close and remove the slow stream"
    );
    assert!(
        tx.send(EncodedChunk {
            output_tokens: None,
            generated_tokens: 0,
            failed: false,
            seq: 7,
            payload: b"after".to_vec(),
            is_final: false,
        })
        .is_err(),
        "upstream keel-link stream must be closed after overflow cap abort"
    );
}

#[test]
fn router_bridge_worker_cache_isolates_models_and_queries_cluster_info() {
    use keel_router::NodeId;
    use keel_router::wire::{
        CLUSTER_INFO, ClusterInfoReply, LOCATE_PREPROCESS, LocatePreprocessReply,
    };
    use std::sync::atomic::AtomicUsize;

    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("bridge-iso-gw"))
        .build()
        .unwrap();
    let gw_loop = rt.loops().next().unwrap().clone();

    let link = Link::new(LinkConfig {
        name: "bridge-iso-node".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let mut router_ep = link
        .endpoint("mock-router", EndpointOpts::default())
        .unwrap();
    let router_addr = router_ep.addr();
    let gw_ep = link
        .endpoint("gw-ingress", EndpointOpts::default())
        .unwrap();

    let calls = Arc::new(AtomicUsize::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let calls_bg = calls.clone();
    let stop_bg = stop.clone();
    let router_thread = std::thread::spawn(move || {
        while !stop_bg.load(Ordering::Acquire) {
            if let Some(Incoming::Request(req)) = router_ep.poll() {
                if req.method() == LOCATE_PREPROCESS.id() {
                    if let Ok((input, resp)) = req.take(&LOCATE_PREPROCESS) {
                        calls_bg.fetch_add(1, Ordering::SeqCst);
                        let model = input.model_id.unwrap_or_else(|| "default".into());
                        let _ = resp.reply(LocatePreprocessReply {
                            worker_node: NodeId(1),
                            worker_proc: format!("worker-{model}"),
                            worker_ep: "preprocess".into(),
                            worker_link_addr: None,
                        });
                    }
                } else if req.method() == CLUSTER_INFO.id()
                    && let Ok((_req, resp)) = req.take(&CLUSTER_INFO)
                {
                    let _ = resp.reply(ClusterInfoReply {
                        local_routes: vec![],
                        key_hints: keel_router::KeyHints {
                            usage: vec![3, 4],
                            ..Default::default()
                        },
                        routes: Vec::new(),
                        healthy_prefill_replicas: 2,
                        healthy_decode_replicas: 3,
                        healthy_preprocess_workers: 4,
                        cache_domains: Vec::new(),
                    });
                }
            } else {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    });

    let (mux, mux_source) = ResponseStreamMux::new(link.clone(), gw_ep);
    let mux = mux.with_link_addr("tcp:192.0.2.5:9000");
    assert_eq!(
        mux.ingress_return().link_addr.as_deref(),
        Some("tcp:192.0.2.5:9000")
    );
    let mux_handle = gw_loop.attach(mux_source);
    let bridge = RouterBridge::new(mux, router_addr, Duration::from_secs(2))
        .with_worker_cache_ttl(Duration::from_secs(10));

    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let b = bridge.clone();
    let task = gw_loop.spawn_local(move || async move {
        let wa = b
            .locate_worker(Some("model-A"), 64, false, None)
            .await
            .unwrap();
        assert_eq!(wa.proc_name, "worker-model-A");

        // Model-B must NOT reuse Model-A via the None slot.
        let wb = b
            .locate_worker(Some("model-B"), 64, false, None)
            .await
            .unwrap();
        assert_eq!(wb.proc_name, "worker-model-B");

        // Untyped None lookup must NOT reuse Model-A or Model-B.
        let wnone = b.locate_worker(None, 64, false, None).await.unwrap();
        assert_eq!(wnone.proc_name, "worker-default");

        // Cluster info RPC works over the shared endpoint.
        let info = b.cluster_info().await.unwrap();
        assert_eq!(info.healthy_prefill_replicas, 2);
        assert_eq!(info.healthy_decode_replicas, 3);
        assert_eq!(info.healthy_preprocess_workers, 4);

        let _ = done_tx.send(());
    });

    done_rx.recv_timeout(Duration::from_secs(3)).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 3);

    stop.store(true, Ordering::Release);
    router_thread.join().unwrap();
    drop(task);
    drop(mux_handle);
    rt.shutdown();
}

#[test]
fn preprocess_worker_raii_guards_prevent_metric_leaks_and_report_media_expired() {
    struct PanicAndTargetHandler;

    impl PreprocessHandler for PanicAndTargetHandler {
        fn preprocess(
            &self,
            _: PreprocessInput,
            _: &MediaStash,
            _: &str,
        ) -> Result<PreprocessOutcome, PreprocessError> {
            unreachable!()
        }

        fn preprocess_with_target(
            &self,
            input: PreprocessInput,
            _stash: &MediaStash,
            _worker_proc: &str,
            _worker_ep: &str,
            worker_link_addr: Option<&str>,
        ) -> Result<PreprocessOutcome, PreprocessError> {
            assert_eq!(worker_link_addr, Some("tcp:192.0.2.9:7000"));
            if input.body == b"panic" {
                panic!("simulated handler panic");
            }
            Ok(PreprocessOutcome::CountTokens { input_tokens: 7 })
        }

        fn decode_media(
            &self,
            _: [u8; 16],
            _: &[u8],
            _: &DecodeMediaReq,
        ) -> Result<DecodeMediaReply, PreprocessError> {
            unreachable!()
        }
    }

    let link = Link::new(LinkConfig {
        name: "pp-raii-node".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let worker_ep = link
        .endpoint("preprocess", EndpointOpts::default())
        .unwrap();
    let mut gw_ep = link.endpoint("gw", EndpointOpts::default()).unwrap();

    let pool = Pool::new(PoolConfig {
        threads: 1,
        lanes: vec![LaneConfig::new("request")],
        ..PoolConfig::default()
    })
    .unwrap();
    let lane = pool.lane("request").unwrap();
    let stash = Arc::new(MediaStash::new(1 << 20));
    let mut worker = PreprocessWorker::new(
        "pp-raii-node".into(),
        worker_ep,
        pool,
        lane,
        Arc::new(PanicAndTargetHandler),
        stash,
    )
    .with_link_addr("tcp:192.0.2.9:7000");

    let target = WorkerTarget {
        proc_name: "pp-raii-node".into(),
        ep_name: "preprocess".into(),
    };
    let client = PreprocessClient::new(link.clone(), Duration::from_secs(3));

    // 1. Handler panic returns 500 internal error and releases inflight/queued_bytes.
    let call_panic = client
        .submit(
            &gw_ep,
            &target,
            PreprocessInput {
                trace_id: 0,
                key_hints: Default::default(),
                req_id: ReqId(601),
                surface: Surface::Chat,
                headers: Vec::new(),
                body: b"panic".to_vec(),
                tier: TierId::new("default"),
                priority: 0,
                tenant: Vec::new(),
                billing: Default::default(),
                ingress: IngressReturn {
                    proc_name: "pp-raii-node".into(),
                    ep_id: 1,
                    link_addr: None,
                },
            },
        )
        .unwrap();

    let deadline = Instant::now() + Duration::from_secs(3);
    let err = loop {
        worker.poll();
        if let Some(Incoming::Reply { call, result }) = gw_ep.poll() {
            assert_eq!(call, call_panic);
            break result.unwrap().take(&RUN_PREPROCESS).unwrap().unwrap_err();
        }
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(2));
    };
    assert_eq!(err.code, "preprocess_panic");
    let report = worker.load_report();
    assert_eq!(report.inflight, 0);
    assert_eq!(report.queued_bytes, 0);

    // 2. Missing/expired media blob returns 502 media_expired (not 400 bad_request).
    let call_decode = gw_ep
        .call(
            target.resolve_addr(&link),
            &DECODE_MEDIA,
            DecodeMediaReq {
                req_id: ReqId(602),
                blob_id: 999_999,
                target_width: 2,
                target_height: 2,
                grid_h: 1,
                grid_w: 1,
            },
            CallOpts::default(),
        )
        .unwrap();
    let dec_err = loop {
        worker.poll();
        if let Some(Incoming::Reply { call, result }) = gw_ep.poll() {
            assert_eq!(call, call_decode);
            break result.unwrap().take(&DECODE_MEDIA).unwrap().unwrap_err();
        }
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(2));
    };
    assert_eq!(dec_err.code, "media_expired");
    assert_eq!(dec_err.http_status(), 502);
}

#[test]
fn http_server_chunked_trailers_408_ready_cors_allow_and_graceful_drain() {
    struct DelayEchoHandler {
        delay: Duration,
    }
    impl GatewayHandler for DelayEchoHandler {
        fn models(&self) -> Vec<String> {
            vec!["m1".into()]
        }
        fn handle<'a>(&'a self, req: HttpApiRequest) -> BoxFuture<'a, GatewayResponse> {
            let delay = self.delay;
            Box::pin(async move {
                if !delay.is_zero() {
                    keel_runtime::sleep(delay).await;
                }
                GatewayResponse::Immediate {
                    status: 200,
                    content_type: "application/json".into(),
                    body: req.body,
                }
            })
        }
    }

    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("http-hardening"))
        .build()
        .unwrap();
    let loop_handle = rt.loops().next().unwrap().clone();

    let ready_flag = Arc::new(AtomicBool::new(false));
    let ready_probe = ready_flag.clone();
    let server = HttpServer::bind(HttpConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        header_read_timeout: Duration::from_millis(120),
        body_read_timeout: Duration::from_millis(120),
        cors_allow_origin: Some("*".into()),
        shutdown_drain_timeout: Duration::from_secs(2),
        ..HttpConfig::default()
    })
    .unwrap()
    .with_readiness_check(move || ready_probe.load(Ordering::Acquire));
    let addr = server.local_addr();

    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let (served_tx, served_rx) = std::sync::mpsc::channel();
    let srv_handle = loop_handle.spawn_local(move || async move {
        let res = server
            .serve(
                Arc::new(DelayEchoHandler {
                    delay: Duration::from_millis(80),
                }),
                Box::pin(async move {
                    let _ = stop_rx.await;
                }),
            )
            .await;
        let _ = served_tx.send(res);
    });

    // 1. GET /ready -> 503 when probe is false, then 200 when flipped to true.
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    s.write_all(b"GET /ready HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut r = String::new();
    s.read_to_string(&mut r).unwrap();
    assert!(r.starts_with("HTTP/1.1 503 Service Unavailable"), "{r}");
    assert!(r.contains("Access-Control-Allow-Origin: *\r\n"), "{r}");

    ready_flag.store(true, Ordering::Release);
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    s.write_all(b"GET /ready HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut r = String::new();
    s.read_to_string(&mut r).unwrap();
    assert!(r.starts_with("HTTP/1.1 200 OK"), "{r}");
    assert!(r.contains(r#"{"status":"ready"}"#), "{r}");

    // 2. HEAD /health returns 200 with Content-Length and empty body.
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    s.write_all(b"HEAD /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut r = String::new();
    s.read_to_string(&mut r).unwrap();
    assert!(r.starts_with("HTTP/1.1 200 OK"), "{r}");
    assert!(r.ends_with("\r\n\r\n"), "HEAD must have empty body: {r:?}");

    // 3. OPTIONS CORS preflight -> 204 No Content with CORS headers; 405 includes Allow header.
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    s.write_all(
        b"OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    )
    .unwrap();
    let mut r = String::new();
    s.read_to_string(&mut r).unwrap();
    assert!(r.starts_with("HTTP/1.1 204 No Content"), "{r}");
    assert!(
        !r.to_ascii_lowercase().contains("content-length"),
        "204 No Content must omit Content-Length: {r}"
    );
    assert!(r.contains("Access-Control-Allow-Methods:"), "{r}");

    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    s.write_all(b"DELETE /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut r = String::new();
    s.read_to_string(&mut r).unwrap();
    assert!(r.starts_with("HTTP/1.1 405 Method Not Allowed"), "{r}");
    assert!(r.contains("Allow: GET, OPTIONS\r\n"), "{r}");

    // 4. Chunked body with RFC 9112 trailers followed by a second Keep-Alive request.
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    s.write_all(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n\
          5\r\nhello\r\n0\r\nX-Trailer: ok\r\nX-Sig: 123\r\n\r\n\
          GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive, close\r\n\r\n",
    )
    .unwrap();
    let mut r = String::new();
    s.read_to_string(&mut r).unwrap();
    assert!(r.contains("hello"), "{r}");
    assert!(
        r.contains(r#"{"status":"ok"}"#),
        "Keep-Alive broke after chunked trailer: {r}"
    );

    // 5. Conflicting Transfer-Encoding + Content-Length -> 400; unsupported TE -> 501.
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    s.write_all(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nContent-Length: 2\r\nConnection: close\r\n\r\n",
    )
    .unwrap();
    let mut r = String::new();
    s.read_to_string(&mut r).unwrap();
    assert!(r.starts_with("HTTP/1.1 400 Bad Request"), "{r}");

    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    s.write_all(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: gzip\r\nConnection: close\r\n\r\n",
    )
    .unwrap();
    let mut r = String::new();
    s.read_to_string(&mut r).unwrap();
    assert!(r.starts_with("HTTP/1.1 501 Not Implemented"), "{r}");

    for (transfer_encoding, status) in [
        ("chunked, chunked", "400 Bad Request"),
        ("chunked, gzip", "400 Bad Request"),
        ("gzip, chunked", "501 Not Implemented"),
    ] {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let request = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: {transfer_encoding}\r\nConnection: close\r\n\r\n"
        );
        s.write_all(request.as_bytes()).unwrap();
        let mut r = String::new();
        s.read_to_string(&mut r).unwrap();
        assert!(r.starts_with(&format!("HTTP/1.1 {status}")), "{r}");
    }

    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    s.write_all(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
    )
    .unwrap();
    let mut r = String::new();
    s.read_to_string(&mut r).unwrap();
    assert!(r.starts_with("HTTP/1.1 400 Bad Request"), "{r}");

    // 6. Slow request header triggers 408 Request Timeout.
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    s.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n")
        .unwrap();
    let mut r = String::new();
    s.read_to_string(&mut r).unwrap();
    assert!(r.starts_with("HTTP/1.1 408 Request Timeout"), "{r}");

    // 7. Graceful shutdown waits for in-flight request to finish before returning.
    let mut inflight_sock = TcpStream::connect(addr).unwrap();
    inflight_sock
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    inflight_sock
        .write_all(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\nConnection: close\r\n\r\ndrain",
        )
        .unwrap();
    std::thread::sleep(Duration::from_millis(15));
    let _ = stop_tx.send(());

    let mut drain_resp = String::new();
    inflight_sock.read_to_string(&mut drain_resp).unwrap();
    assert!(drain_resp.starts_with("HTTP/1.1 200 OK"), "{drain_resp}");
    assert!(drain_resp.ends_with("drain"), "{drain_resp}");
    served_rx
        .recv_timeout(Duration::from_secs(2))
        .unwrap()
        .unwrap();

    drop(srv_handle);
    rt.shutdown();
}

#[test]
fn router_bridge_dials_remote_worker_on_demand_from_worker_link_addr() {
    use keel_router::NodeId;
    use keel_router::wire::{LOCATE_PREPROCESS, LocatePreprocessReply};

    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("ondemand-gw"))
        .add_loop(LoopConfig::thread("ondemand-worker"))
        .build()
        .unwrap();
    let mut loops = rt.loops();
    let gw_loop = loops.next().unwrap().clone();
    let worker_loop = loops.next().unwrap().clone();

    // Remote worker listening on TCP; Gateway has NOT pre-dialed it.
    let worker_link = Link::new_runtime(LinkConfig {
        name: "remote-pp-1".into(),
        listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
        ..LinkConfig::default()
    })
    .unwrap();
    let worker_listen_str = worker_link.local_addr().unwrap().to_string();
    let worker_ep = worker_link
        .endpoint("preprocess", EndpointOpts::default())
        .unwrap();
    let worker_link_src = worker_loop.attach(
        worker_link
            .runtime_source(|_, _| keel_runtime::Flow::Idle)
            .unwrap(),
    );
    let pool = Pool::new(PoolConfig {
        threads: 1,
        lanes: vec![LaneConfig::new("request")],
        ..PoolConfig::default()
    })
    .unwrap();
    let lane = pool.lane("request").unwrap();
    let worker = PreprocessWorker::new(
        "remote-pp-1".into(),
        worker_ep,
        pool,
        lane,
        Arc::new(DummyPreprocessHandler),
        Arc::new(MediaStash::new(1 << 20)),
    );
    let worker_src = worker_loop.attach(PreprocessWorkerSource::new(
        worker,
        Duration::from_secs(60),
        Duration::from_secs(5),
    ));

    // Gateway + mock Router sharing `gw_link`.
    let gw_link = Link::new_runtime(LinkConfig {
        name: "gw-ondemand".into(),
        listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
        ..LinkConfig::default()
    })
    .unwrap();
    let gw_ep = gw_link
        .endpoint("gw-ingress", EndpointOpts::default())
        .unwrap();
    let mut router_ep = gw_link
        .endpoint("mock-router", EndpointOpts::default())
        .unwrap();
    let router_addr = router_ep.addr();
    let gw_link_src = gw_loop.attach(
        gw_link
            .runtime_source(|_, _| keel_runtime::Flow::Idle)
            .unwrap(),
    );

    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = stop.clone();
    let addr_for_router = worker_listen_str.clone();
    let router_thread = std::thread::spawn(move || {
        while !stop_bg.load(Ordering::Acquire) {
            if let Some(Incoming::Request(req)) = router_ep.poll() {
                if req.method() == LOCATE_PREPROCESS.id()
                    && let Ok((_input, resp)) = req.take(&LOCATE_PREPROCESS)
                {
                    let _ = resp.reply(LocatePreprocessReply {
                        worker_node: NodeId(7),
                        worker_proc: "remote-pp-1".into(),
                        worker_ep: "preprocess".into(),
                        worker_link_addr: Some(addr_for_router.clone()),
                    });
                }
            } else {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    });

    let (mux, mux_source) = ResponseStreamMux::new(gw_link.clone(), gw_ep);
    assert!(mux.ingress_return().link_addr.is_some());
    let mux_handle = gw_loop.attach(mux_source);
    let bridge = RouterBridge::new(mux.clone(), router_addr, Duration::from_secs(3));

    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let b = bridge.clone();
    let m = mux.clone();
    let task = gw_loop.spawn_local(move || async move {
        // locate_worker should dial `remote-pp-1` on demand and await session Up.
        let target = b
            .locate_worker(Some("demo-model"), 128, false, None)
            .await
            .unwrap();
        assert_eq!(target.proc_name, "remote-pp-1");
        assert_eq!(
            b.cached_worker_link_addr(Some("demo-model")).as_deref(),
            Some(worker_listen_str.as_str())
        );

        // Immediately issuing RUN_PREPROCESS succeeds over the newly dialed session.
        let worker_addr = target.resolve_addr(m.link());
        let outcome = m
            .call(
                worker_addr,
                &RUN_PREPROCESS,
                PreprocessInput {
                    trace_id: 0,
                    key_hints: Default::default(),
                    req_id: ReqId(777),
                    surface: Surface::CountTokens,
                    headers: Vec::new(),
                    body: b"abcdef".to_vec(),
                    tier: TierId::new("default"),
                    priority: 0,
                    tenant: Vec::new(),
                    billing: Default::default(),
                    ingress: m.ingress_return(),
                },
                CallOpts::default(),
            )
            .await
            .unwrap()
            .unwrap();
        match outcome {
            PreprocessOutcome::CountTokens { input_tokens } => assert_eq!(input_tokens, 6),
            other => panic!("unexpected outcome: {other:?}"),
        }
        let _ = done_tx.send(());
    });

    done_rx.recv_timeout(Duration::from_secs(5)).unwrap();

    stop.store(true, Ordering::Release);
    router_thread.join().unwrap();
    drop(task);
    drop(mux_handle);
    drop(gw_link_src);
    drop(worker_src);
    drop(worker_link_src);
    rt.shutdown();
}

#[test]
fn preprocess_worker_cancel_queued_task_releases_raii_metrics() {
    use std::sync::atomic::AtomicUsize;

    struct BlockingHandler {
        release: Arc<AtomicBool>,
        runs: Arc<AtomicUsize>,
        entered: std::sync::Mutex<Option<std::sync::mpsc::Sender<()>>>,
    }

    impl PreprocessHandler for BlockingHandler {
        fn preprocess(
            &self,
            input: PreprocessInput,
            _: &MediaStash,
            _: &str,
        ) -> Result<PreprocessOutcome, PreprocessError> {
            self.runs.fetch_add(1, Ordering::SeqCst);
            if let Some(tx) = self.entered.lock().unwrap().take() {
                let _ = tx.send(());
            }
            while !self.release.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(2));
            }
            Ok(PreprocessOutcome::CountTokens {
                input_tokens: input.body.len() as u32,
            })
        }

        fn decode_media(
            &self,
            _: [u8; 16],
            _: &[u8],
            _: &DecodeMediaReq,
        ) -> Result<DecodeMediaReply, PreprocessError> {
            unreachable!()
        }
    }

    struct ReleaseOnDrop(Arc<AtomicBool>);
    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let link = Link::new(LinkConfig {
        name: "pp-cancel-raii".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let worker_ep = link
        .endpoint("preprocess", EndpointOpts::default())
        .unwrap();
    let mut gw_ep = link.endpoint("gw", EndpointOpts::default()).unwrap();

    let pool = Pool::new(PoolConfig {
        threads: 1,
        lanes: vec![LaneConfig::new("request")],
        ..PoolConfig::default()
    })
    .unwrap();
    let lane = pool.lane("request").unwrap();
    let release = Arc::new(AtomicBool::new(false));
    let _release_guard = ReleaseOnDrop(release.clone());
    let runs = Arc::new(AtomicUsize::new(0));
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let handler = Arc::new(BlockingHandler {
        release: release.clone(),
        runs: runs.clone(),
        entered: std::sync::Mutex::new(Some(entered_tx)),
    });
    let mut worker = PreprocessWorker::new(
        "pp-cancel-raii".into(),
        worker_ep,
        pool,
        lane,
        handler,
        Arc::new(MediaStash::new(1 << 20)),
    )
    .with_admission(&keel_gateway::admission::RequestLimits {
        max_requests: Some(3),
        max_bytes: Some(400),
        tiers: [(
            "fast".into(),
            keel_gateway::admission::RequestQuota {
                reserve_requests: 1,
                reserve_bytes: 50,
                ..Default::default()
            },
        )]
        .into(),
    })
    .unwrap();

    let target = WorkerTarget {
        proc_name: "pp-cancel-raii".into(),
        ep_name: "preprocess".into(),
    };
    let client = PreprocessClient::new(link.clone(), Duration::from_secs(5));

    // Task 1 occupies the single worker thread.
    let c1 = client
        .submit(
            &gw_ep,
            &target,
            PreprocessInput {
                trace_id: 0,
                key_hints: Default::default(),
                req_id: ReqId(801),
                surface: Surface::CountTokens,
                headers: Vec::new(),
                body: vec![b'a'; 100],
                tier: TierId::new("default"),
                priority: 0,
                tenant: Vec::new(),
                billing: Default::default(),
                ingress: IngressReturn {
                    proc_name: "pp-cancel-raii".into(),
                    ep_id: 1,
                    link_addr: None,
                },
            },
        )
        .unwrap();
    worker.poll();
    entered_rx.recv_timeout(Duration::from_secs(3)).unwrap();

    // Task 2 sits queued behind Task 1.
    let c2 = client
        .submit(
            &gw_ep,
            &target,
            PreprocessInput {
                trace_id: 0,
                key_hints: Default::default(),
                req_id: ReqId(802),
                surface: Surface::CountTokens,
                headers: Vec::new(),
                body: vec![b'b'; 250],
                tier: TierId::new("default"),
                priority: 0,
                tenant: Vec::new(),
                billing: Default::default(),
                ingress: IngressReturn {
                    proc_name: "pp-cancel-raii".into(),
                    ep_id: 1,
                    link_addr: None,
                },
            },
        )
        .unwrap();
    worker.poll();
    assert_eq!(worker.load_report().inflight, 2);
    assert_eq!(worker.load_report().queued_bytes, 350);

    let remaining = worker.load_report().headroom;
    assert_eq!((remaining[0].requests, remaining[0].body_bytes), (0, 0));
    assert_eq!((remaining[1].requests, remaining[1].body_bytes), (1, 50));
    let rejected = client
        .submit(
            &gw_ep,
            &target,
            PreprocessInput {
                trace_id: 0,
                req_id: ReqId(803),
                surface: Surface::CountTokens,
                body: vec![1],
                tier: TierId::new("default"),
                priority: 0,
                ingress: IngressReturn {
                    proc_name: "pp-cancel-raii".into(),
                    ep_id: 1,
                    link_addr: None,
                },
                headers: vec![],
                key_hints: Default::default(),
                tenant: vec![],
                billing: Default::default(),
            },
        )
        .unwrap();
    let until = Instant::now() + Duration::from_secs(3);
    loop {
        worker.poll();
        if let Some(Incoming::Reply { call, result }) = gw_ep.poll() {
            assert_eq!(call, rejected);
            let err = result.unwrap().take(&RUN_PREPROCESS).unwrap().unwrap_err();
            assert_eq!(err.code, "preprocess_tier_full");
            break;
        }
        assert!(Instant::now() < until);
        std::thread::yield_now();
    }

    // Cancel queued Task 2, then release Task 1: Task 2 is dropped without executing,
    // yet its RAII guard releases both `inflight` and `queued_bytes`.
    client.cancel(&gw_ep, c2);
    worker.poll();
    release.store(true, Ordering::Release);

    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        worker.poll();
        if let Some(Incoming::Reply { call, .. }) = gw_ep.poll()
            && call == c1
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    while (worker.load_report().inflight > 0 || worker.load_report().queued_bytes > 0)
        && Instant::now() < deadline
    {
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(worker.load_report().inflight, 0);
    assert_eq!(worker.load_report().queued_bytes, 0);
    let remaining = worker.load_report().headroom;
    assert_eq!((remaining[0].requests, remaining[0].body_bytes), (2, 350));
    assert_eq!((remaining[1].requests, remaining[1].body_bytes), (3, 400));
    assert_eq!(
        runs.load(Ordering::SeqCst),
        1,
        "cancelled queued task must be dropped without running handler"
    );
}

#[test]
fn preprocess_worker_without_cache_rejects_spill_rpc() {
    use keel_router::wire::{CHUNK_SPILL_RPC, ChunkSpillRequest};
    let link = Link::new(LinkConfig {
        name: "pp-chunk-spill".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let worker_ep = link
        .endpoint("preprocess", EndpointOpts::default())
        .unwrap();
    let worker_addr = worker_ep.addr();
    let mut peer_ep = link.endpoint("peer-pp", EndpointOpts::default()).unwrap();
    let pool = Pool::new(PoolConfig {
        threads: 1,
        lanes: vec![LaneConfig::new("request")],
        ..PoolConfig::default()
    })
    .unwrap();
    let lane = pool.lane("request").unwrap();
    let mut worker = PreprocessWorker::new(
        "pp-chunk-spill".into(),
        worker_ep,
        pool,
        lane,
        Arc::new(DummyPreprocessHandler),
        Arc::new(MediaStash::new(1 << 20)),
    );
    let id = peer_ep
        .call(
            worker_addr,
            &CHUNK_SPILL_RPC,
            ChunkSpillRequest {
                source: Default::default(),
                target: Default::default(),
                batch_id: 1,
                drain_epoch: 0,
                entries: vec![],
            },
            Default::default(),
        )
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        link.poll();
        worker.poll();
        if let Some(keel_link::Incoming::Reply { call, result }) = peer_ep.poll() {
            assert_eq!(call, id);
            assert!(result.is_err());
            break;
        }
        assert!(Instant::now() < deadline);
    }
}

#[test]
fn decode_media_cancel_does_not_evict_or_tombstone_other_req_blobs() {
    struct BlockingDecodeHandler {
        started: Arc<std::sync::Barrier>,
        release: Arc<std::sync::Barrier>,
    }

    impl PreprocessHandler for BlockingDecodeHandler {
        fn preprocess(
            &self,
            _: PreprocessInput,
            _: &MediaStash,
            _: &str,
        ) -> Result<PreprocessOutcome, PreprocessError> {
            unreachable!()
        }

        fn decode_media(
            &self,
            media_id: [u8; 16],
            compressed: &[u8],
            req: &DecodeMediaReq,
        ) -> Result<DecodeMediaReply, PreprocessError> {
            if req.blob_id == 1 {
                self.started.wait();
                self.release.wait();
            }
            Ok(DecodeMediaReply {
                media_id,
                width: 1,
                height: 1,
                grid_h: 1,
                grid_w: 1,
                rgb8: compressed.to_vec(),
            })
        }
    }

    let link = Link::new(LinkConfig {
        name: "pp-decode-cancel-node".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let worker_ep = link
        .endpoint("preprocess", EndpointOpts::default())
        .unwrap();
    let worker_addr = worker_ep.addr();
    let mut caller_ep = link
        .endpoint("prefill-caller", EndpointOpts::default())
        .unwrap();

    let pool = Pool::new(PoolConfig {
        threads: 2,
        lanes: vec![LaneConfig::new("request")],
        ..PoolConfig::default()
    })
    .unwrap();
    let lane = pool.lane("request").unwrap();
    let stash = Arc::new(MediaStash::new(1 << 20));
    let req_id = ReqId(4242);
    let blob1 = stash
        .insert(req_id, [1u8; 16], Bytes::from_static(b"image-one"))
        .unwrap();
    let blob2 = stash
        .insert(req_id, [2u8; 16], Bytes::from_static(b"image-two"))
        .unwrap();
    assert_eq!(blob1, 1);
    assert_eq!(blob2, 2);

    let started = Arc::new(std::sync::Barrier::new(2));
    let release = Arc::new(std::sync::Barrier::new(2));
    let mut worker = PreprocessWorker::new(
        "pp-decode-cancel-node".into(),
        worker_ep,
        pool,
        lane,
        Arc::new(BlockingDecodeHandler {
            started: started.clone(),
            release: release.clone(),
        }),
        stash.clone(),
    );

    let c1 = caller_ep
        .call(
            worker_addr,
            &DECODE_MEDIA,
            DecodeMediaReq {
                req_id,
                blob_id: blob1,
                target_width: 1,
                target_height: 1,
                grid_h: 1,
                grid_w: 1,
            },
            CallOpts::default(),
        )
        .unwrap();

    let start_driver = std::thread::spawn(move || {
        started.wait();
    });
    let deadline = Instant::now() + Duration::from_secs(3);
    while !start_driver.is_finished() && Instant::now() < deadline {
        worker.poll();
        std::thread::sleep(Duration::from_millis(1));
    }
    start_driver.join().unwrap();

    caller_ep.cancel(c1);
    for _ in 0..20 {
        worker.poll();
        std::thread::sleep(Duration::from_millis(1));
    }
    release.wait();

    assert!(
        stash.get(blob2).is_some(),
        "cancelling one DECODE_MEDIA RPC must not remove sibling blobs from MediaStash"
    );
    let blob3 = stash
        .insert(req_id, [3u8; 16], Bytes::from_static(b"image-three"))
        .expect("req_id must not be tombstoned after DECODE_MEDIA cancel");
    assert!(stash.get(blob3).is_some());

    let c2 = caller_ep
        .call(
            worker_addr,
            &DECODE_MEDIA,
            DecodeMediaReq {
                req_id,
                blob_id: blob2,
                target_width: 1,
                target_height: 1,
                grid_h: 1,
                grid_w: 1,
            },
            CallOpts::default(),
        )
        .unwrap();

    let mut reply2 = None;
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        worker.poll();
        if let Some(Incoming::Reply { call, result }) = caller_ep.poll()
            && call == c2
        {
            reply2 = Some(result.unwrap().take(&DECODE_MEDIA).unwrap().unwrap());
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(reply2.expect("blob2 decode reply").rgb8, b"image-two");
}

#[test]
fn buffered_response_stream_enforces_max_buffered_response_bytes() {
    use keel_router::wire::RESPONSE_STREAM;

    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("mux-buf-cap"))
        .build()
        .unwrap();
    let gw_loop = rt.loops().next().unwrap().clone();

    let link = Link::new(LinkConfig {
        name: "mux-buf-cap-node".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let gw_ep = link
        .endpoint("gw-ingress", EndpointOpts::default())
        .unwrap();
    let gw_addr = gw_ep.addr();
    let decode_ep = link
        .endpoint("decode-master", EndpointOpts::default())
        .unwrap();

    let (mux, mux_source) = ResponseStreamMux::new(link.clone(), gw_ep);
    let mux = mux.with_max_buffered_response_bytes(16);
    let mux_handle = gw_loop.attach(mux_source);

    let req_id = ReqId(8801);
    let waiter = mux.register(req_id, Surface::Chat, false);
    let sink = Arc::new(FlagCancelSink {
        cancelled: AtomicBool::new(false),
    });
    let guard = CancelGuard::new(req_id, sink.clone());
    guard.mark_submitted();

    let (resp_tx, resp_rx) = std::sync::mpsc::channel();
    let wait_task = gw_loop.spawn_local(move || async move {
        let resp = waiter.wait(guard).await;
        let _ = resp_tx.send(resp);
    });

    let mut stream_tx = decode_ep
        .open_stream(
            gw_addr,
            &RESPONSE_STREAM,
            ResponseHead {
                req_id,
                is_stream: false,
                status_code: 200,
                content_type: "application/json".into(),
            },
            StreamOpts::default(),
        )
        .unwrap();
    stream_tx
        .send(EncodedChunk {
            output_tokens: None,
            generated_tokens: 0,
            failed: false,
            seq: 0,
            payload: vec![b'a'; 10],
            is_final: false,
        })
        .unwrap();
    stream_tx
        .send(EncodedChunk {
            output_tokens: None,
            generated_tokens: 0,
            failed: false,
            seq: 1,
            payload: vec![b'b'; 10],
            is_final: false,
        })
        .unwrap();

    let resp = resp_rx.recv_timeout(Duration::from_secs(3)).unwrap();
    match resp {
        GatewayResponse::Immediate { status, body, .. } => {
            assert_eq!(status, 502);
            let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(parsed["error"]["code"], "response_too_large");
            assert!(sink.cancelled.load(Ordering::SeqCst));
        }
        GatewayResponse::Stream { .. } => panic!("expected Immediate error"),
    }

    assert_eq!(mux.active_stream_count(), 0);
    drop(stream_tx);
    drop(wait_task);
    drop(mux_handle);
    rt.shutdown();
}

#[test]
fn select_worker_on_loop_does_not_spin_and_ensure_peer_cleans_waiters_on_timeout() {
    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("bridge-nonblock"))
        .build()
        .unwrap();
    let gw_loop = rt.loops().next().unwrap().clone();

    let link = Link::new_runtime(LinkConfig {
        name: "bridge-nonblock-node".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link
        .endpoint("stalled-router", EndpointOpts::default())
        .unwrap();
    let router_addr = router_ep.addr();
    let gw_ep = link
        .endpoint("gw-ingress", EndpointOpts::default())
        .unwrap();
    let link_handle = gw_loop.attach(
        link.runtime_source(|_, _| keel_runtime::Flow::Idle)
            .unwrap(),
    );
    let (mux, mux_source) = ResponseStreamMux::new(link.clone(), gw_ep);
    let mux_handle = gw_loop.attach(mux_source);
    let bridge = RouterBridge::new(mux.clone(), router_addr, Duration::from_secs(2));

    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let b = bridge.clone();
    let m = mux.clone();
    let task = gw_loop.spawn_local(move || async move {
        let started = Instant::now();
        assert!(b.select_worker(Some("m-none"), 64, false, None).is_none());
        assert!(
            started.elapsed() < Duration::from_millis(10),
            "select_worker on loop must not busy-spin; elapsed={:?}",
            started.elapsed()
        );

        let err = m
            .ensure_peer_connected(
                "unreachable-peer",
                "tcp:127.0.0.1:1",
                Duration::from_millis(25),
            )
            .await
            .unwrap_err();
        assert_eq!(err.code, "peer_dial_timeout");
        assert_eq!(m.peer_up_waiter_count(), 0);

        let err = m
            .ensure_peer_connected(
                "bad-addr-peer",
                "not-a-valid-addr",
                Duration::from_millis(25),
            )
            .await
            .unwrap_err();
        assert!(!err.code.is_empty());
        assert_eq!(m.peer_up_waiter_count(), 0);

        let _ = done_tx.send(());
    });

    done_rx.recv_timeout(Duration::from_secs(3)).unwrap();
    drop(router_ep);
    drop(task);
    drop(mux_handle);
    drop(link_handle);
    rt.shutdown();
}

#[test]
fn pipelined_request_does_not_permanently_disable_disconnect_detection() {
    struct PipelinedHandler {
        second_started: parking_lot::Mutex<Option<std::sync::mpsc::Sender<()>>>,
        second_cancelled: Arc<AtomicBool>,
    }

    struct DropFlag(Arc<AtomicBool>);
    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    impl GatewayHandler for PipelinedHandler {
        fn models(&self) -> Vec<String> {
            vec!["m".into()]
        }

        fn handle<'a>(&'a self, req: HttpApiRequest) -> BoxFuture<'a, GatewayResponse> {
            Box::pin(async move {
                if req.body == b"first" {
                    GatewayResponse::Immediate {
                        status: 200,
                        content_type: "application/json".into(),
                        body: b"{\"ok\":1}".to_vec(),
                    }
                } else {
                    let _flag = DropFlag(self.second_cancelled.clone());
                    if let Some(tx) = self.second_started.lock().take() {
                        let _ = tx.send(());
                    }
                    std::future::pending::<GatewayResponse>().await
                }
            })
        }
    }

    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("http-pipe-disconnect"))
        .build()
        .unwrap();
    let lp = rt.loops().next().unwrap().clone();

    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let second_cancelled = Arc::new(AtomicBool::new(false));
    let handler = Arc::new(PipelinedHandler {
        second_started: parking_lot::Mutex::new(Some(started_tx)),
        second_cancelled: second_cancelled.clone(),
    });

    let server = HttpServer::bind(HttpConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        ..HttpConfig::default()
    })
    .unwrap();
    let addr = server.local_addr();
    let (shutdown_tx, shutdown_rx) = keel_runtime::sync::oneshot::channel::<()>();
    let srv_task = lp.spawn_local(move || async move {
        let _ = server
            .serve(
                handler,
                Box::pin(async move {
                    let _ = shutdown_rx.await;
                }),
            )
            .await;
    });

    let mut client = TcpStream::connect(addr).unwrap();
    client
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    let req1 =
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\n\r\nfirst";
    let req2 =
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 6\r\n\r\nsecond";
    client
        .write_all(format!("{req1}{req2}").as_bytes())
        .unwrap();

    let mut resp1 = String::new();
    let mut chunk = [0u8; 256];
    while !resp1.contains("{\"ok\":1}") {
        let n = client.read(&mut chunk).unwrap();
        assert!(
            n > 0,
            "unexpected EOF reading first pipelined response: {resp1}"
        );
        resp1.push_str(&String::from_utf8_lossy(&chunk[..n]));
    }

    started_rx.recv_timeout(Duration::from_secs(3)).unwrap();
    // Leave another request queued in the socket while request 2 waits.
    client.write_all(req1.as_bytes()).unwrap();
    std::thread::sleep(Duration::from_millis(220));
    assert!(!second_cancelled.load(Ordering::Acquire));
    drop(client);

    let deadline = Instant::now() + Duration::from_secs(3);
    while !second_cancelled.load(Ordering::Acquire) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(
        second_cancelled.load(Ordering::Acquire),
        "request 2 must re-enable disconnect detection once pipelined buffer is drained"
    );

    let _ = shutdown_tx.send(());
    drop(srv_task);
    rt.shutdown();
}

#[test]
fn peer_down_preserves_dialed_addr_and_allows_backoff_reconnect_or_address_change() {
    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("mux-down-reconnect"))
        .build()
        .unwrap();
    let gw_loop = rt.loops().next().unwrap().clone();

    let remote1 = Link::new_runtime(LinkConfig {
        name: "remote-pp-down".into(),
        listen: Some("tcp:127.0.0.1:0".parse().unwrap()),
        ..LinkConfig::default()
    })
    .unwrap();
    let addr1 = remote1.local_addr().unwrap().to_string();
    let remote1_src = gw_loop.attach(
        remote1
            .runtime_source(|_, _| keel_runtime::Flow::Idle)
            .unwrap(),
    );

    let gw_link = Link::new_runtime(LinkConfig {
        name: "gw-down-node".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let gw_ep = gw_link
        .endpoint("gw-ingress", EndpointOpts::default())
        .unwrap();
    let gw_src = gw_loop.attach(
        gw_link
            .runtime_source(|_, _| keel_runtime::Flow::Idle)
            .unwrap(),
    );
    let (mux, mux_source) = ResponseStreamMux::new(gw_link.clone(), gw_ep);
    let mux_handle = gw_loop.attach(mux_source);

    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let m = mux.clone();
    let gl = gw_link.clone();
    let r1 = remote1.clone();
    let addr1_clone = addr1.clone();
    let task = gw_loop.spawn_local(move || async move {
        let peer = m
            .ensure_peer_connected("remote-pp-down", &addr1_clone, Duration::from_secs(3))
            .await
            .unwrap();
        let (first_session, _) = gl.session(peer).expect("initial session up");

        // Drop the session from the remote side; keel-link receives PeerEvent::Down and schedules
        // exponential backoff reconnect. Calling dial_if_needed with the same address must not
        // tear down the in-progress backoff dial.
        let gw_peer = r1.peer("gw-down-node");
        r1.close_session(gw_peer);
        let wait_down_deadline = keel_runtime::now() + Duration::from_secs(2);
        while gl.session(peer).is_some() && keel_runtime::now() < wait_down_deadline {
            keel_runtime::sleep(Duration::from_millis(5)).await;
        }
        assert!(gl.session(peer).is_none(), "expected session to drop");

        let _ = m.dial_if_needed("remote-pp-down", &addr1_clone).unwrap();
        let reconnected = m
            .ensure_peer_connected("remote-pp-down", &addr1_clone, Duration::from_secs(3))
            .await
            .unwrap();
        assert_eq!(reconnected, peer);
        let (second_session, _) = gl.session(peer).expect("reconnected session up");
        assert_ne!(second_session, first_session);
        assert_eq!(m.peer_up_waiter_count(), 0);
        let _ = done_tx.send(());
    });

    done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    drop(task);
    drop(mux_handle);
    drop(gw_src);
    drop(remote1_src);
    rt.shutdown();
}

#[test]
fn response_mux_overflow_rotates_recovers_and_retires_without_polling_blocked_streams() {
    use keel_runtime::{Budget, LoopId};

    let link = Link::new(LinkConfig {
        name: "mux-overflow-fair".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let ep = link.endpoint("mux", EndpointOpts::default()).unwrap();
    let decode = link.endpoint("decode", EndpointOpts::default()).unwrap();
    let (mux, mut source) = ResponseStreamMux::with_channel_capacity(link, ep, 2);
    let mux = mux.with_overflow_limits(8, 1024);
    let target = Addr {
        peer: Peer::LOCAL,
        ep: EpId(mux.ingress_return().ep_id),
    };
    let rt = Runtime::builder()
        .add_loop(LoopConfig::current("mux").source_budget(1).budget(Budget {
            tasks: 1,
            ..Budget::default()
        }))
        .build()
        .unwrap();
    let id = LoopId(0);
    let chunk = |seq: u64, is_final| EncodedChunk {
        output_tokens: None,
        generated_tokens: 0,
        failed: false,
        seq,
        payload: seq.to_string().into_bytes(),
        is_final,
    };
    let mut open = |req_id: ReqId| {
        let waiter = mux.register(req_id, Surface::Chat, true);
        let tx = decode
            .open_stream(
                target,
                &RESPONSE_STREAM,
                ResponseHead {
                    req_id,
                    status_code: 200,
                    content_type: "text/event-stream".into(),
                    is_stream: true,
                },
                StreamOpts::default(),
            )
            .unwrap();
        assert!(source.poll() > 0);
        let guard = CancelGuard::new(
            req_id,
            Arc::new(FlagCancelSink {
                cancelled: AtomicBool::new(false),
            }),
        );
        let GatewayResponse::Stream {
            chunks,
            cancel_guard,
            ..
        } = rt.block_on(id, waiter.wait(guard)).unwrap()
        else {
            panic!("expected a streaming response");
        };
        cancel_guard.disarm();
        (tx, chunks)
    };
    let (mut first, mut a) = open(ReqId(1));
    let (mut second, mut b) = open(ReqId(2));
    let (mut failed, mut c) = open(ReqId(3));
    let (mut closed, d) = open(ReqId(4));
    let (mut fast, mut e) = open(ReqId(5));
    let (mut variable, mut f) = open(ReqId(6));
    for seq in 0..4 {
        first.send(chunk(seq, seq == 3)).unwrap();
        second.send(chunk(seq, seq == 3)).unwrap();
        closed.send(chunk(seq, false)).unwrap();
        variable.send(chunk(seq, false)).unwrap();
    }
    failed.send(chunk(0, false)).unwrap();
    failed.send(chunk(1, false)).unwrap();
    fast.send(chunk(0, true)).unwrap();
    source.poll();
    assert_eq!(e.try_recv().unwrap(), chunk(0, true));
    assert_eq!(mux.active_stream_count(), 5);

    // A failure can be the first overflow frame on an otherwise normal stream.
    decode
        .send(
            target,
            &JOB_FAILED,
            JobFailedMsg {
                req_id: ReqId(3),
                error: ApiError::upstream("decode_error", "decode stopped"),
            },
            SendOpts::default(),
        )
        .unwrap();
    source.poll();
    let handle = rt.loop_handle(id).attach(source);
    let turn = || rt.block_on(id, async {}).unwrap();
    for _ in 0..12 {
        turn();
    }
    let entries = || rt.stats().loops[0].tasks["keel-gateway-ingress"].entries;
    let blocked = entries();
    for _ in 0..10 {
        turn();
    }
    assert_eq!(entries(), blocked);
    assert_eq!(rt.stats().loops[0].timer_count, 0);

    // Both consumers free two slots, but the one-unit budget forces rotation.
    for rx in [&mut a, &mut b] {
        assert_eq!(rx.try_recv().unwrap(), chunk(0, false));
        assert_eq!(rx.try_recv().unwrap(), chunk(1, false));
    }
    turn();
    assert_eq!(a.try_recv().unwrap(), chunk(2, false));
    assert_eq!(b.try_recv(), Err(mpsc::TryRecvError::Empty));
    turn();
    assert_eq!(b.try_recv().unwrap(), chunk(2, false));
    turn();
    turn();
    assert_eq!(a.try_recv().unwrap(), chunk(3, true));
    assert_eq!(b.try_recv().unwrap(), chunk(3, true));
    assert_eq!(mux.active_stream_count(), 3);

    // A large frame fits after both queued small frames move to the receiver.
    // Emptying the channel and enqueueing this input before the next drive
    // exercises the incremental admission path under a one-unit budget.
    assert_eq!(f.try_recv().unwrap(), chunk(0, false));
    assert_eq!(f.try_recv().unwrap(), chunk(1, false));
    let large = EncodedChunk {
        output_tokens: None,
        generated_tokens: 0,
        failed: false,
        seq: 4,
        payload: vec![7; 1024],
        is_final: true,
    };
    variable.send(large.clone()).unwrap();
    for _ in 0..5 {
        turn();
    }
    assert_eq!(f.try_recv().unwrap(), chunk(2, false));
    assert_eq!(f.try_recv().unwrap(), chunk(3, false));
    for _ in 0..5 {
        turn();
    }
    assert_eq!(f.try_recv().unwrap(), large);

    // Closing a blocked receiver also wakes its observer and aborts the upstream.
    drop(d);
    assert_eq!(c.try_recv().unwrap(), chunk(0, false));
    for _ in 0..4 {
        turn();
    }
    assert_eq!(c.try_recv().unwrap(), chunk(1, false));
    let error = c.try_recv().unwrap();
    assert!(error.is_final);
    assert!(
        String::from_utf8(error.payload)
            .unwrap()
            .contains("decode stopped")
    );
    assert_eq!(mux.active_stream_count(), 0);
    assert!(closed.send(chunk(4, false)).is_err());
    assert!(!handle.is_finished());
}

#[test]
fn generation_pipeline_handles_count_and_cleans_media_on_router_rejection() {
    use keel_gateway::{GenerationPipeline, GenerationRoute};
    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("generation"))
        .build()
        .unwrap();
    let lp = rt.loops().next().unwrap().clone();
    let link = Link::new(LinkConfig {
        name: "pipeline".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let ep = |name| link.endpoint(name, EndpointOpts::default()).unwrap();
    let router_ep = ep("router");
    let router_addr = router_ep.addr();
    let router = Router::new(
        default_policy(),
        RouterConfig {
            max_prefill_queue_requests: 0,
            ..RouterConfig::default()
        },
    );
    let _router = lp.attach(RouterSource::new(
        RouterEndpoint::new(router, link.clone(), router_ep),
        Duration::from_millis(5),
    ));
    let pool = Pool::new(PoolConfig {
        threads: 1,
        lanes: vec![LaneConfig::new("request")],
        ..PoolConfig::default()
    })
    .unwrap();
    let lane = pool.lane("request").unwrap();
    let worker = PreprocessWorker::new(
        "pipeline".into(),
        ep("preprocess"),
        pool,
        lane,
        Arc::new(DummyPreprocessHandler),
        Arc::new(MediaStash::new(1024)),
    );
    let load = worker.load_provider();
    let _worker = lp.attach(PreprocessWorkerSource::new(
        worker,
        Duration::from_secs(60),
        Duration::ZERO,
    ));
    let (mux, source) = ResponseStreamMux::new(link.clone(), ep("gateway"));
    let _mux = lp.attach(source);
    let pipeline = GenerationPipeline::from_router(
        Arc::new(ReqIdGenerator::new(88)),
        RouterBridge::new(mux.clone(), router_addr, Duration::from_secs(3)),
    )
    .with_fixed_worker(WorkerTarget {
        proc_name: "pipeline".into(),
        ep_name: "preprocess".into(),
    });
    let (tx, rx) = std::sync::mpsc::channel();
    let _request = lp.spawn_local(move || async move {
        for surface in [Surface::CountTokens, Surface::Chat] {
            let req = HttpApiRequest {
                context: Default::default(),
                surface,
                headers: Vec::new(),
                body: vec![0; 9],
            };
            let route = GenerationRoute {
                model_hint: Some("demo-model".into()),
                has_media_hint: true,
                affinity_key: None,
                tier: TierId::new("default"),
                priority: 0,
                tenant: Vec::new(),
                billing: Default::default(),
            };
            let GatewayResponse::Immediate { status, body, .. } =
                pipeline.dispatch(req, route).await
            else {
                panic!("unexpected stream")
            };
            tx.send((status, String::from_utf8(body).unwrap())).unwrap();
        }
    });
    let receive = || rx.recv_timeout(Duration::from_secs(5)).unwrap();
    let (status, count) = receive();
    assert_eq!(status, 200);
    assert!(count.contains("\"input_tokens\":9"));
    let (status, error) = receive();
    assert!(
        status >= 400 && error.contains("prefill_queue_full"),
        "{status} {error}"
    );
    let deadline = Instant::now() + Duration::from_secs(2);
    while load().stash_used_bytes > 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(load().stash_used_bytes, 0);
    assert_eq!(load().inflight, 0);
    assert_eq!(mux.pending_count(), 0);
    rt.shutdown();
}

#[test]
fn http_tier_reservations_hold_through_uploads_and_charge_chunks() {
    use keel_gateway::admission::{RequestLimits, RequestQuota};

    struct Echo;
    impl GatewayHandler for Echo {
        fn models(&self) -> Vec<String> {
            vec![]
        }
        fn admission_tier<'a>(&'a self, headers: &'a [(String, String)]) -> &'a str {
            headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("x-keel-tier"))
                .map_or("", |(_, v)| v.as_str())
        }
        fn handle<'a>(&'a self, req: HttpApiRequest) -> BoxFuture<'a, GatewayResponse> {
            Box::pin(async move {
                GatewayResponse::Immediate {
                    status: 200,
                    content_type: "application/json".into(),
                    body: req.body,
                }
            })
        }
    }

    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("tier-admission"))
        .build()
        .unwrap();
    let server = HttpServer::bind(HttpConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        admission: RequestLimits {
            max_requests: Some(3),
            max_bytes: Some(10),
            tiers: [(
                "fast".into(),
                RequestQuota {
                    reserve_requests: 1,
                    reserve_bytes: 3,
                    ..Default::default()
                },
            )]
            .into(),
        },
        ..HttpConfig::default()
    })
    .unwrap();
    let addr = server.local_addr();
    let (tx, rx) = oneshot::channel();
    let handle = rt.loops().next().unwrap().spawn_local(move || async move {
        server
            .serve(
                Arc::new(Echo),
                Box::pin(async move {
                    let _ = rx.await;
                }),
            )
            .await
            .unwrap();
    });

    let connect = || {
        let s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        s
    };
    let post = |fields: &str| {
        let mut s = connect();
        write!(
            s,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n{fields}"
        )
        .unwrap();
        let mut response = String::new();
        s.read_to_string(&mut response).unwrap();
        response
    };
    let mut slow = connect();
    slow.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: 6\r\nExpect: 100-continue\r\n\r\n").unwrap();
    let mut interim = [0; 25];
    slow.read_exact(&mut interim).unwrap();
    assert_eq!(&interim, b"HTTP/1.1 100 Continue\r\n\r\n");

    let r = post("Expect: 100-continue\r\nContent-Length: 2\r\n\r\n");
    assert!(
        r.starts_with("HTTP/1.1 429") && r.contains("gateway_tier_full"),
        "{r}"
    );
    // An upload may start before the client sees the admission decision.
    for _ in 0..16 {
        let mut s = connect();
        s.set_nodelay(true).unwrap();
        s.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: 2\r\n\r\n").unwrap();
        s.write_all(b"{}").unwrap();
        let mut response = String::new();
        s.read_to_string(&mut response).unwrap();
        assert!(response.starts_with("HTTP/1.1 429") && response.contains("gateway_tier_full"));
    }
    let r = post("Transfer-Encoding: chunked\r\n\r\n1\r\na\r\n1\r\n");
    assert!(r.starts_with("HTTP/1.1 429"), "{r}");
    let r = post("X-Keel-Tier: fast\r\nContent-Length: 4\r\n\r\ntrue");
    assert!(r.starts_with("HTTP/1.1 200"), "{r}");
    slow.write_all(b"123456").unwrap();
    let mut response = String::new();
    slow.read_to_string(&mut response).unwrap();
    assert!(response.starts_with("HTTP/1.1 200"));
    let r = post("Content-Length: 7\r\n\r\n1234567");
    assert!(r.starts_with("HTTP/1.1 200"), "{r}");
    let _ = tx.send(());
    drop(handle);
    rt.shutdown();
}

#[test]
fn response_wakes_can_unregister_during_open_and_delivery() {
    use std::task::{Context, Poll, Wake, Waker};
    struct Cancel(ResponseStreamMux, ReqId);
    impl Wake for Cancel {
        fn wake(self: Arc<Self>) {
            self.0.unregister(self.1);
        }
    }
    let link = Link::new(LinkConfig {
        name: "mux-reentrant".into(),
        ..Default::default()
    })
    .unwrap();
    let ep = link.endpoint("mux", EndpointOpts::default()).unwrap();
    let decode = link.endpoint("decode", EndpointOpts::default()).unwrap();
    let (mux, mut source) = ResponseStreamMux::new(link, ep);
    let target = Addr {
        peer: Peer::LOCAL,
        ep: EpId(mux.ingress_return().ep_id),
    };
    for req_id in [ReqId(101), ReqId(102), ReqId(103)] {
        let waiter = mux.register(req_id, Surface::Chat, true);
        let waker = Waker::from(Arc::new(Cancel(mux.clone(), req_id)));
        let mut cx = Context::from_waker(&waker);
        let guard = CancelGuard::new(
            req_id,
            Arc::new(FlagCancelSink {
                cancelled: AtomicBool::new(false),
            }),
        );
        let mut response = Box::pin(waiter.wait(guard));
        if req_id == ReqId(101) {
            assert!(response.as_mut().poll(&mut cx).is_pending());
        }
        let mut tx = decode
            .open_stream(
                target,
                &RESPONSE_STREAM,
                ResponseHead {
                    req_id,
                    status_code: 200,
                    content_type: "text/event-stream".into(),
                    is_stream: true,
                },
                StreamOpts::default(),
            )
            .unwrap();
        source.poll();
        if req_id == ReqId(102) {
            let Poll::Ready(GatewayResponse::Stream { mut chunks, .. }) =
                response.as_mut().poll(&mut cx)
            else {
                panic!("expected stream")
            };
            assert!(chunks.poll_recv(&mut cx).is_pending());
            tx.send(EncodedChunk {
                output_tokens: None,
                generated_tokens: 0,
                failed: false,
                seq: 1,
                payload: vec![1],
                is_final: false,
            })
            .unwrap();
            source.poll();
            assert_eq!(chunks.try_recv().unwrap().payload, [1]);
        }
        drop(response);
        assert_eq!(mux.active_stream_count(), 0);
        assert_eq!(mux.pending_count(), 0);
    }
}

#[test]
fn dropping_an_unpolled_mux_call_cancels_the_started_rpc() {
    use keel_router::wire::{CLUSTER_INFO, ClusterInfoReq};
    let link = Link::new(LinkConfig {
        name: "mux-call-drop".into(),
        ..Default::default()
    })
    .unwrap();
    let ep = link.endpoint("mux", EndpointOpts::default()).unwrap();
    let mut peer = link.endpoint("router", EndpointOpts::default()).unwrap();
    let (mux, _source) = ResponseStreamMux::new(link, ep);
    let to = Addr {
        peer: Peer::LOCAL,
        ep: peer.id(),
    };
    let call = mux.call(
        to,
        &CLUSTER_INFO,
        ClusterInfoReq::default(),
        CallOpts::default(),
    );
    let Some(Incoming::Request(_request)) = peer.poll() else {
        panic!("missing request")
    };
    drop(call);
    assert!(matches!(peer.poll(), Some(Incoming::Cancel(_))));
}

#[test]
fn gateway_cancellation_follows_queued_messages_and_survives_send_pressure() {
    use keel_link::{Flush, Message, Prio};
    use keel_router::wire::CANCEL_JOB;
    let router = Link::new(LinkConfig {
        name: "cancel-router".into(),
        listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
        ..Default::default()
    })
    .unwrap();
    let mut receiver = router.endpoint("router", Default::default()).unwrap();
    let mut config = LinkConfig {
        name: "cancel-gateway".into(),
        ..Default::default()
    };
    config.limits.send_high_water = 2048;
    let link = Link::new(config).unwrap();
    let peer = link
        .dial(DialSpec {
            name: router.name().into(),
            addr: router.local_addr().unwrap(),
            retry: Retry::Never,
        })
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while link.session(peer).is_none() {
        link.poll();
        router.poll();
        assert!(Instant::now() < deadline);
    }
    let to = Addr {
        peer,
        ep: receiver.id(),
    };
    let ep = link.endpoint("ingress", Default::default()).unwrap();
    let (mux, mut source) = ResponseStreamMux::new(link.clone(), ep);
    let bridge = RouterBridge::new(mux.clone(), to, Duration::from_secs(1));
    const FILL: Message<Vec<u8>> = Message::new("test.fill", 1);
    mux.send(
        to,
        &FILL,
        vec![0; 1950],
        SendOpts {
            prio: Prio::Normal,
            flush: Flush::Defer,
        },
    )
    .unwrap();
    bridge.cancel_job(ReqId(1));
    bridge.cancel_job(ReqId(2));
    link.flush();
    let mut seen = Vec::new();
    while seen.len() < 3 {
        link.poll();
        router.poll();
        source.poll();
        while let Some(Incoming::Message(env)) = receiver.poll() {
            if env.method() == FILL.id() {
                seen.push(0);
            } else {
                seen.push(env.take(&CANCEL_JOB).unwrap().req_id.0);
            }
        }
        assert!(Instant::now() < deadline);
    }
    assert_eq!(seen, [0, 1, 2]);
}

#[test]
fn delayed_router_disconnect_only_fails_waiters_from_its_session() {
    let router = Link::new(LinkConfig {
        name: "router-delayed".into(),
        listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
        ..Default::default()
    })
    .unwrap();
    let gateway = Link::new(LinkConfig {
        name: "gateway-delayed".into(),
        ..Default::default()
    })
    .unwrap();
    let ep = gateway.endpoint("ingress", Default::default()).unwrap();
    let (mux, mut source) = ResponseStreamMux::new(gateway.clone(), ep);
    let connect = || {
        let peer = gateway
            .dial(DialSpec {
                name: router.name().into(),
                addr: router.local_addr().unwrap(),
                retry: Retry::Never,
            })
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            gateway.poll();
            router.poll();
            if let Some((session, _)) = gateway.session(peer) {
                return (peer, session);
            }
            assert!(Instant::now() < deadline);
        }
    };
    let (peer, first) = connect();
    source.poll();
    let old = mux.register_with_router(ReqId(1), Surface::Chat, true, Some(peer));
    gateway.close_session(peer);
    let (same_peer, second) = connect();
    assert_eq!(same_peer, peer);
    assert_ne!(first, second);
    let new = mux.register_with_router(ReqId(2), Surface::Chat, true, Some(peer));
    assert_eq!(mux.pending_count(), 2);
    source.poll();
    assert_eq!(mux.pending_count(), 1);
    drop(old);
    assert_eq!(mux.pending_count(), 1);
    drop(new);
    assert_eq!(mux.pending_count(), 0);
}

#[test]
fn reuse_port_workers_share_ephemeral_port_and_delivery_counts_and_drain() {
    let config = HttpConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        ..Default::default()
    };
    assert!(HttpServer::bind_workers(config.clone(), 0).is_err());
    let servers = HttpServer::bind_workers(config, 2).unwrap();
    let addr = servers[0].local_addr();
    assert_ne!(addr.port(), 0);
    assert_eq!(servers[1].local_addr(), addr);
    let runtime = Runtime::builder()
        .add_loop(LoopConfig::thread("test-http-0"))
        .add_loop(LoopConfig::thread("test-http-1"))
        .build()
        .unwrap();
    let delivery = keel_gateway::DeliveryMetrics::for_tiers(["fast"]);
    let (done, drained) = std::sync::mpsc::channel();
    let mut tasks = Vec::new();
    let mut visited = Vec::new();
    for (i, (server, lp)) in servers.into_iter().zip(runtime.loops()).enumerate() {
        let hit = Arc::new(AtomicBool::new(false));
        visited.push(hit.clone());
        let server = server.with_readiness_check(move || {
            hit.store(true, Ordering::Release);
            true
        });
        let handler = Arc::new(TestGatewayHandler {
            delivery: delivery.clone(),
            ids: ReqIdGenerator::new(i as u16),
            cancel_sink: Arc::new(FlagCancelSink {
                cancelled: AtomicBool::new(false),
            }),
        });
        let (stop, stopped) = oneshot::channel::<()>();
        let done = done.clone();
        let task = lp.spawn_local(move || async move {
            server
                .serve(
                    handler,
                    Box::pin(async move {
                        let _ = stopped.await;
                    }),
                )
                .await
                .unwrap();
            done.send(()).unwrap();
        });
        tasks.push((stop, task));
    }
    for _ in 0..64 {
        let mut socket = TcpStream::connect(addr).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        socket.write_all(b"GET /ready HTTP/1.1\r\nHost: localhost\r\n\r\nPOST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}").unwrap();
        let mut reply = String::new();
        socket.read_to_string(&mut reply).unwrap();
        assert_eq!(reply.matches("HTTP/1.1 200").count(), 2, "{reply}");
        assert!(reply.contains("data: [DONE]"));
    }
    assert!(visited.iter().all(|v| v.load(Ordering::Acquire)));
    for (stop, _task) in tasks {
        stop.send(()).unwrap();
    }
    for _ in 0..2 {
        drained.recv_timeout(Duration::from_secs(3)).unwrap();
    }
    runtime.shutdown();
    let groups = delivery.snapshot().groups;
    assert_eq!(groups[0].totals.completed_streams, 64);
    assert_eq!(groups[0].totals.active, 0);
    assert!(TcpStream::connect(addr).is_err());
}

#[test]
fn models_schema_and_messages_http_read_errors_match_surface() {
    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("protocol-compat-gw"))
        .build()
        .unwrap();
    let lp = rt.loops().next().unwrap().clone();
    let cfg = HttpConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        max_body_bytes: 16,
        body_read_timeout: Duration::from_millis(80),
        ..HttpConfig::default()
    };
    let server = HttpServer::bind(cfg).unwrap();
    let addr = server.local_addr();
    let handler = Arc::new(TestGatewayHandler {
        delivery: keel_gateway::DeliveryMetrics::default(),
        ids: ReqIdGenerator::new(1),
        cancel_sink: Arc::new(FlagCancelSink {
            cancelled: AtomicBool::new(false),
        }),
    });
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let _srv = lp.spawn_local(move || async move {
        let _ = server
            .serve(
                handler,
                Box::pin(async move {
                    let _ = stop_rx.await;
                }),
            )
            .await;
    });

    // 1. GET /v1/models returns OpenAI-compatible Model entries with numeric `created`.
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    s.write_all(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut raw = String::new();
    s.read_to_string(&mut raw).unwrap();
    assert!(raw.starts_with("HTTP/1.1 200 OK"), "{raw}");
    let body = raw.split_once("\r\n\r\n").unwrap().1;
    let models: serde_json::Value = serde_json::from_str(body).unwrap();
    assert_eq!(models["object"], "list");
    let first = &models["data"][0];
    assert_eq!(first["id"], "demo-model");
    assert_eq!(first["object"], "model");
    assert!(first["created"].is_u64());
    assert_eq!(first["owned_by"], "system");

    // 2. POST /v1/messages exceeding max_body_bytes via Content-Length uses Anthropic error envelope.
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    s.write_all(
        b"POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: 32\r\nConnection: close\r\n\r\n",
    )
    .unwrap();
    let mut raw = String::new();
    s.read_to_string(&mut raw).unwrap();
    assert!(raw.starts_with("HTTP/1.1 413 Payload Too Large"), "{raw}");
    let err: serde_json::Value =
        serde_json::from_str(raw.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(err["type"], "error");
    assert_eq!(err["error"]["type"], "request_too_large");

    // 3. POST /v1/messages chunked upload exceeding max_body_bytes uses Anthropic error envelope.
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    s.write_all(
        b"POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n\
          11\r\n0123456789abcdefg\r\n0\r\n\r\n",
    )
    .unwrap();
    let mut raw = String::new();
    s.read_to_string(&mut raw).unwrap();
    assert!(raw.starts_with("HTTP/1.1 413 Payload Too Large"), "{raw}");
    let err: serde_json::Value =
        serde_json::from_str(raw.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(err["type"], "error");
    assert_eq!(err["error"]["type"], "request_too_large");

    // 4. POST /v1/messages body read timeout uses Anthropic error envelope.
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    s.write_all(
        b"POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: 10\r\nConnection: close\r\n\r\n{",
    )
    .unwrap();
    let mut raw = String::new();
    s.read_to_string(&mut raw).unwrap();
    assert!(raw.starts_with("HTTP/1.1 408 Request Timeout"), "{raw}");
    let err: serde_json::Value =
        serde_json::from_str(raw.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(err["type"], "error");
    assert_eq!(err["error"]["type"], "invalid_request_error");

    // 5. Trailing slashes, absolute-form request targets, and missing/parameterized Content-Type succeed.
    for req_bytes in [
        b"GET /v1/models/ HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n".as_slice(),
        b"GET http://localhost:8000/v1/models/?foo=bar HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        b"POST /v1/messages/ HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
        b"POST http://localhost:8000/v1/chat/completions/ HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
    ] {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        s.write_all(req_bytes).unwrap();
        let mut raw = String::new();
        s.read_to_string(&mut raw).unwrap();
        assert!(
            raw.starts_with("HTTP/1.1 200 OK"),
            "expected 200 for {:?}, got {raw}",
            std::str::from_utf8(req_bytes)
        );
    }

    let _ = stop_tx.send(());
    rt.shutdown();
}
