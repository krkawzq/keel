use keel_engine::SessionDriver as EngineClient;
use std::os::fd::AsRawFd;
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};

use keel_engine::{
    DefaultPolicy, Domain, KvPool, KvPoolSpec, Layouts, LocalCache, Notice, Output, Replica,
    ReplicaConfig, Request,
};
use keel_engine_mock::{MockConfig, mock_binary_path};
use keel_engine_protocol::{
    ClientConfig, ExecMode, KvLayout, SamplingParams, SpawnConfig, StepBucket,
};
use keel_render::FinishReason;
use keel_transport::{Fabric, FabricConfig};
use parking_lot::Mutex;
use serde_json::json;

#[derive(Default)]
struct CaptureOutput {
    state: Mutex<CaptureState>,
}

#[derive(Default)]
struct CaptureState {
    tokens: Vec<u32>,
    finish: Option<FinishReason>,
}

impl Output for CaptureOutput {
    fn append(&self, _epoch: u32, tokens: &[u32]) -> bool {
        self.state.lock().tokens.extend_from_slice(tokens);
        true
    }

    fn finish(&self, _epoch: u32, reason: FinishReason) -> bool {
        self.state.lock().finish = Some(reason);
        true
    }
}

fn wait_ready(replica: &Replica, timeout: Duration) {
    let mut pfd = libc::pollfd {
        fd: replica.wait_fd().as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    let ms = timeout.as_millis().min(i32::MAX as u128) as i32;
    // SAFETY: pfd points to a live pollfd.
    let _ = unsafe { libc::poll(&mut pfd, 1, ms) };
}

fn drive_until<T>(
    replica: &mut Replica,
    timeout: Duration,
    mut check: impl FnMut(&mut Replica, Vec<Notice>) -> Option<T>,
) -> T {
    let start = Instant::now();
    loop {
        replica.poll();
        let notices = replica.take_notices();
        if let Some(val) = check(replica, notices) {
            return val;
        }
        assert!(
            start.elapsed() < timeout,
            "replica timed out waiting for event"
        );
        wait_ready(replica, Duration::from_millis(10));
    }
}

fn make_request(id: u64, tokens: Vec<u32>, max_new: u32) -> (Request, Arc<CaptureOutput>) {
    let out = Arc::new(CaptureOutput::default());
    let req = Request {
        id,
        tokens,
        media: Vec::new(),
        sampling: SamplingParams {
            seed: 42 + id,
            ..SamplingParams::default()
        },
        max_new_tokens: max_new,
        priority: 0,
        tenant: b"tenant-a".to_vec(),
        extra: Vec::new(),
        top_logprobs: None,
        output: out.clone(),
    };
    (req, out)
}

#[test]
fn lookahead_decode_and_prefix_cache_reuse_on_master_kv_pool() {
    let cfg = MockConfig {
        page_tokens: 4,
        max_queue_depth: 4,
        ..MockConfig::default()
    };
    let mut client =
        keel_engine::SessionDriver::step(cfg.spawn(mock_binary_path()).expect("spawn mock engine"))
            .unwrap();
    let fabric = Fabric::new(FabricConfig::default()).expect("fabric");
    let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
    let layouts = Arc::new(Layouts::default());

    let kv_pool = KvPool::alloc_and_attach(
        &fabric,
        cache.as_ref(),
        &layouts,
        &mut client,
        &KvPoolSpec::default(),
    )
    .expect("alloc & attach Master KV pool");

    let mut replica = Replica::open(
        client,
        kv_pool,
        cache,
        fabric,
        layouts,
        Box::new(DefaultPolicy {
            lookahead: true,
            ..DefaultPolicy::default()
        }),
        ReplicaConfig::default(),
    )
    .expect("open replica");

    // Request 1: 8-token prompt (2 full pages), generate 6 tokens via lookahead decode.
    let prompt = vec![10, 11, 12, 13, 14, 15, 16, 17];
    let (req1, out1) = make_request(1, prompt.clone(), 6);
    replica.submit(req1).expect("submit req1");

    let (outputs1, usage1) = drive_until(&mut replica, Duration::from_secs(5), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished {
                id: 1,
                outputs,
                usage,
                ..
            } => Some((outputs, usage)),
            Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
            _ => None,
        })
    });
    assert_eq!(outputs1, 6);
    assert_eq!(out1.state.lock().tokens.len(), 6);
    assert_eq!(out1.state.lock().finish, Some(FinishReason::Length));
    assert_eq!(usage1.hit, 0);

    // Request 2: shares the first 8 prompt tokens + 2 new tokens -> must hit the 2 sealed pages!
    let mut prompt2 = prompt;
    prompt2.extend_from_slice(&[18, 19]);
    let (req2, out2) = make_request(2, prompt2, 4);
    replica.submit(req2).expect("submit req2");

    let (outputs2, usage2) = drive_until(&mut replica, Duration::from_secs(5), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished {
                id: 2,
                outputs,
                usage,
                ..
            } => Some((outputs, usage)),
            Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
            _ => None,
        })
    });
    assert_eq!(outputs2, 4);
    assert_eq!(out2.state.lock().tokens.len(), 4);
    assert!(
        usage2.hit >= 2,
        "expected >= 2 physical prefix page hits, got {:?}",
        usage2
    );

    replica.drain();
    drive_until(&mut replica, Duration::from_secs(5), |_, notices| {
        notices.into_iter().find(|n| matches!(n, Notice::Drained))
    });
}

#[test]
fn external_uds_connect_and_ext_call_rpc() {
    let sock_path =
        std::env::temp_dir().join(format!("keel-engine-mock-uds-{}.sock", std::process::id()));
    let _ = std::fs::remove_file(&sock_path);

    let cfg = MockConfig::default();
    let mut child = Command::new(mock_binary_path())
        .arg("--uds")
        .arg(&sock_path)
        .arg("--config-json")
        .arg(serde_json::to_string(&cfg).unwrap())
        .spawn()
        .expect("spawn external UDS mock engine");

    let start = Instant::now();
    let mut client = loop {
        match EngineClient::connect(&sock_path, ClientConfig::default()) {
            Ok(c) => break c,
            Err(_) if start.elapsed() < Duration::from_secs(5) => {
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => panic!("failed to connect to external engine UDS: {e}"),
        }
    };

    let (ready, state, _) = client.health().expect("health before activation");
    assert!(!ready);
    assert_eq!(state, keel_engine_protocol::SessionState::Selected);
    let fabric = Fabric::new(FabricConfig::default()).unwrap();
    let cache = LocalCache::new(Domain::of(client.capabilities()));
    let layouts = Arc::new(Layouts::default());
    let _pool = KvPool::alloc_and_attach(
        &fabric,
        &cache,
        &layouts,
        &mut client,
        &KvPoolSpec::default(),
    )
    .unwrap();
    let (ready, state, _) = client.health().expect("health after activation");
    assert!(ready);
    assert_eq!(state, keel_engine_protocol::SessionState::Active);

    let (reply, fds) = client
        .ext_call("ping", json!({"hello": "world"}), &[])
        .expect("ext_call ping");
    assert!(fds.is_empty());
    assert_eq!(reply["pong"], json!(true));
    assert_eq!(reply["echo"]["hello"], json!("world"));

    client.shutdown(true).expect("graceful shutdown");
    let status = child.wait().expect("wait external child");
    assert!(status.success());
}

#[test]
fn chunked_prefill_mixed_batch_and_speculative_decoding() {
    let cfg = MockConfig {
        page_tokens: 4,
        max_queue_depth: 2,
        support_spec: true,
        ..MockConfig::default()
    };
    let mut client =
        keel_engine::SessionDriver::step(cfg.spawn(mock_binary_path()).expect("spawn mock"))
            .unwrap();
    let fabric = Fabric::new(FabricConfig::default()).expect("fabric");
    let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
    let layouts = Arc::new(Layouts::default());
    let kv_pool = KvPool::alloc_and_attach(
        &fabric,
        cache.as_ref(),
        &layouts,
        &mut client,
        &KvPoolSpec::default(),
    )
    .expect("kv pool");

    let mut replica = Replica::open(
        client,
        kv_pool,
        cache,
        fabric,
        layouts,
        Box::new(DefaultPolicy {
            prefill_chunk: 5,
            allow_mixed: true,
            spec_width: 3,
            lookahead: true,
            ..DefaultPolicy::default()
        }),
        ReplicaConfig::default(),
    )
    .expect("open replica");

    // 13-token prompt requires 3 prefill chunks (5 + 5 + 3), then SpecDraft/SpecVerify decode.
    let (req1, out1) = make_request(1, (1..=13).collect(), 7);
    let (req2, out2) = make_request(2, (101..=106).collect(), 5);
    replica.submit(req1).unwrap();
    replica.submit(req2).unwrap();

    let mut done = 0;
    drive_until(&mut replica, Duration::from_secs(5), |_, notices| {
        for n in notices {
            match n {
                Notice::Finished { .. } => done += 1,
                Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
                _ => {}
            }
        }
        (done == 2).then_some(())
    });

    assert_eq!(out1.state.lock().tokens.len(), 7);
    assert_eq!(out2.state.lock().tokens.len(), 5);
}

#[test]
fn disaggregated_prefill_decode_handoff_between_two_slave_engines() {
    let cfg = MockConfig {
        page_tokens: 4,
        has_handoff: true,
        ..MockConfig::default()
    };
    let fabric = Fabric::new(FabricConfig::default()).expect("fabric");

    let mut p_client =
        keel_engine::SessionDriver::step(cfg.spawn(mock_binary_path()).expect("spawn P engine"))
            .unwrap();
    let mut d_client =
        keel_engine::SessionDriver::step(cfg.spawn(mock_binary_path()).expect("spawn D engine"))
            .unwrap();

    let cache = Arc::new(LocalCache::new(Domain::of(p_client.capabilities())));
    let layouts = Arc::new(Layouts::default());

    let p_pool = KvPool::alloc_and_attach(
        &fabric,
        cache.as_ref(),
        &layouts,
        &mut p_client,
        &KvPoolSpec::default(),
    )
    .expect("P kv pool");
    let d_pool = KvPool::alloc_and_attach(
        &fabric,
        cache.as_ref(),
        &layouts,
        &mut d_client,
        &KvPoolSpec::default(),
    )
    .expect("D kv pool");

    let mut p_replica = Replica::open(
        p_client,
        p_pool,
        cache.clone(),
        fabric.clone(),
        layouts.clone(),
        Box::new(DefaultPolicy::default()),
        ReplicaConfig::default(),
    )
    .expect("open P replica");

    let mut d_replica = Replica::open(
        d_client,
        d_pool,
        cache,
        fabric,
        layouts,
        Box::new(DefaultPolicy::default()),
        ReplicaConfig::default(),
    )
    .expect("open D replica");

    let prompt = vec![21, 22, 23, 24, 25, 26]; // 1 full page + 2 tail tokens
    let (p_req, _) = make_request(10, prompt.clone(), 5);
    p_replica.prefill(p_req).expect("submit prefill");

    let handoff = drive_until(&mut p_replica, Duration::from_secs(5), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Handoff { id: 10, handoff } => Some(handoff),
            Notice::Failed { id, error, .. } => panic!("P req {id} failed: {error}"),
            _ => None,
        })
    });
    let first_tok = handoff.first_token;

    let (d_req, d_out) = make_request(10, prompt, 5);
    d_replica.resume(handoff, d_req).expect("resume on D");

    let outputs = drive_until(&mut d_replica, Duration::from_secs(5), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished {
                id: 10, outputs, ..
            } => Some(outputs),
            Notice::Failed { id, error, .. } => panic!("D req {id} failed: {error}"),
            _ => None,
        })
    });
    assert_eq!(outputs, 5);
    let toks = d_out.state.lock().tokens.clone();
    assert_eq!(toks.len(), 5);
    assert_eq!(toks[0], first_tok);
}

#[test]
fn engine_slave_crash_is_isolated_and_recovered_by_replace() {
    let cfg = MockConfig {
        page_tokens: 4,
        max_queue_depth: 1,
        ..MockConfig::default()
    };
    let fabric = Fabric::new(FabricConfig::default()).expect("fabric");
    let mut client1 =
        keel_engine::SessionDriver::step(cfg.spawn(mock_binary_path()).expect("spawn engine 1"))
            .unwrap();
    let cache = Arc::new(LocalCache::new(Domain::of(client1.capabilities())));
    let layouts = Arc::new(Layouts::default());

    // Arm crash on the 2nd ticket (after Prefill succeeds, during Decode).
    client1
        .ext_call("inject_crash_after", json!({"tickets": 2}), &[])
        .expect("arm crash");

    let pool1 = KvPool::alloc_and_attach(
        &fabric,
        cache.as_ref(),
        &layouts,
        &mut client1,
        &KvPoolSpec::default(),
    )
    .expect("pool 1");

    let mut replica = Replica::open(
        client1,
        pool1,
        cache.clone(),
        fabric.clone(),
        layouts.clone(),
        Box::new(DefaultPolicy {
            lookahead: false,
            ..DefaultPolicy::default()
        }),
        ReplicaConfig::default(),
    )
    .expect("open replica");

    let (req, out) = make_request(77, vec![1, 2, 3, 4, 5], 4);
    replica.submit(req).expect("submit req");

    // Wait for Engine crash notice.
    drive_until(&mut replica, Duration::from_secs(5), |_, notices| {
        notices
            .into_iter()
            .find(|n| matches!(n, Notice::Dead { .. }))
    });

    // Spawn a fresh Engine Slave, allocate & attach a fresh KV pool, and replace.
    let mut client2 =
        keel_engine::SessionDriver::step(cfg.spawn(mock_binary_path()).expect("spawn engine 2"))
            .unwrap();
    let pool2 = KvPool::alloc_and_attach(
        &fabric,
        cache.as_ref(),
        &layouts,
        &mut client2,
        &KvPoolSpec::default(),
    )
    .expect("pool 2");
    replica
        .replace(client2, pool2)
        .expect("replace dead engine");

    // Preserved request automatically replays and finishes cleanly!
    drive_until(&mut replica, Duration::from_secs(5), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished { id: 77, .. } => Some(()),
            Notice::Failed { id, error, .. } => panic!("recovered req {id} failed: {error}"),
            _ => None,
        })
    });
    assert_eq!(out.state.lock().tokens.len(), 4);
}

#[test]
fn layer_major_prepare_auto_slots_and_stop_token_ids_e2e() {
    // Spawn keel-engine-mock via CLI --layer-major + --available-kv-bytes.
    let mut spawn = SpawnConfig::new(mock_binary_path());
    spawn.args = vec![
        "--layer-major".into(),
        "--available-kv-bytes".into(),
        (128 * 64 + 37).to_string(),
    ];
    let mut client = EngineClient::spawn(spawn).expect("spawn --layer-major mock");
    let rank0 = &client.capabilities().kv_kinds[0].ranks[0];
    assert_eq!(rank0.layout, KvLayout::LayerMajor);
    assert_eq!(client.offer().memory.ranks[0].free_bytes, 128 * 64 + 37);

    let fabric = Fabric::new(FabricConfig::default()).expect("fabric");
    let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
    let layouts = Arc::new(Layouts::default());

    // every_page_slots == 0 must auto-compute 32 slots from available_kv_bytes.
    let kv_pool = KvPool::alloc_and_attach(
        &fabric,
        cache.as_ref(),
        &layouts,
        &mut client,
        &KvPoolSpec {
            every_page_slots: 0,
            align: 64,
            ..KvPoolSpec::default()
        },
    )
    .expect("alloc & attach LayerMajor KV pool with auto slots");
    assert_eq!(kv_pool.every_page_slots(), 32);

    // Verify KvPool::attach_to sent the Prepare barrier.
    let (stats, _) = client
        .ext_call("pool_stats", json!({}), &[])
        .expect("pool_stats");
    assert_eq!(stats["prepared"], json!(true));
    assert_eq!(stats["prepare_count"], json!(1));

    let mut replica = Replica::open(
        client,
        kv_pool,
        cache,
        fabric,
        layouts,
        Box::new(DefaultPolicy {
            lookahead: true,
            ..DefaultPolicy::default()
        }),
        ReplicaConfig::default(),
    )
    .expect("open LayerMajor replica");

    // Request 1 & 2: verify prefix cache reuse on the LayerMajor KV pool.
    let prompt = vec![30, 31, 32, 33, 34, 35, 36, 37];
    let (req1, out1) = make_request(100, prompt.clone(), 4);
    replica.submit(req1).expect("submit req1");
    let outputs1 = drive_until(&mut replica, Duration::from_secs(5), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished {
                id: 100, outputs, ..
            } => Some(outputs),
            Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
            _ => None,
        })
    });
    assert_eq!(outputs1, 4);
    assert_eq!(out1.state.lock().tokens.len(), 4);

    let mut prompt2 = prompt;
    prompt2.extend_from_slice(&[38, 39]);
    let (req2, out2) = make_request(101, prompt2, 4);
    replica.submit(req2).expect("submit req2");
    let usage2 = drive_until(&mut replica, Duration::from_secs(5), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished { id: 101, usage, .. } => Some(usage),
            Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
            _ => None,
        })
    });
    assert_eq!(out2.state.lock().tokens.len(), 4);
    assert!(
        usage2.hit >= 2,
        "expected >= 2 physical prefix page hits on LayerMajor pool, got {:?}",
        usage2
    );

    // Request 3 & 4: short prompt (< page_tokens, no cached prefix) with identical seed
    // so Request 4 reproduces the exact token stream and stops early via stop_token_ids.
    let short_prompt = vec![50, 51, 52];
    let (req3, out3) = make_request(102, short_prompt.clone(), 6);
    replica.submit(req3).expect("submit req3");
    drive_until(&mut replica, Duration::from_secs(5), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished { id: 102, .. } => Some(()),
            Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
            _ => None,
        })
    });
    let baseline_tokens = out3.state.lock().tokens.clone();
    assert_eq!(baseline_tokens.len(), 6);

    let stop_target = baseline_tokens[2];
    let out4 = Arc::new(CaptureOutput::default());
    let req4 = Request {
        id: 103,
        tokens: short_prompt,
        media: Vec::new(),
        sampling: SamplingParams {
            seed: 42 + 102,
            stop_token_ids: vec![(stop_target + 1) % 1024, stop_target],
            ..SamplingParams::default()
        },
        max_new_tokens: 10,
        priority: 0,
        tenant: b"tenant-a".to_vec(),
        extra: Vec::new(),
        top_logprobs: None,
        output: out4.clone(),
    };
    replica
        .submit(req4)
        .expect("submit req4 with stop_token_ids");
    let reason4 = drive_until(&mut replica, Duration::from_secs(5), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished {
                id: 103, reason, ..
            } => Some(reason),
            Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
            _ => None,
        })
    });
    assert_eq!(reason4, FinishReason::Stop);
    assert_eq!(out4.state.lock().finish, Some(FinishReason::Stop));
    assert_eq!(out4.state.lock().tokens, baseline_tokens[..3]);

    // Verify Prepare updates client.capabilities().buckets when the Engine returns new buckets.
    let updated_buckets = vec![StepBucket {
        mode: ExecMode::Decode,
        rows: vec![1, 2, 8, 32],
        contexts: vec![512, 2048],
    }];
    let cfg = MockConfig {
        layout: KvLayout::LayerMajor,
        available_kv_bytes: Some(128 * 48),
        prepared_buckets: updated_buckets.clone(),
        ..MockConfig::default()
    };
    let mut client_buckets = keel_engine::SessionDriver::step(
        cfg.spawn(mock_binary_path())
            .expect("spawn mock with buckets"),
    )
    .unwrap();
    let fabric2 = Fabric::new(FabricConfig::default()).expect("fabric2");
    let cache2 = Arc::new(LocalCache::new(Domain::of(client_buckets.capabilities())));
    let layouts2 = Arc::new(Layouts::default());
    let _pool2 = KvPool::alloc_and_attach(
        &fabric2,
        cache2.as_ref(),
        &layouts2,
        &mut client_buckets,
        &KvPoolSpec {
            every_page_slots: 0,
            ..KvPoolSpec::default()
        },
    )
    .expect("alloc & attach with prepared_buckets");
    assert_eq!(
        client_buckets
            .registration()
            .captured_shapes
            .as_ref()
            .unwrap()
            .len(),
        updated_buckets[0].rows.len()
    );
    client_buckets.shutdown(true).expect("shutdown");
}
