use std::os::fd::AsRawFd;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use keel_engine::SessionDriver as EngineClient;
use keel_engine::{
    DefaultPolicy, Domain, KvPool, KvPoolSpec, Layouts, LocalCache, MediaInput, MediaPixels,
    Notice, Output, Replica, ReplicaConfig, Request,
};
use keel_engine_protocol::{Coverage, KvLayout, SamplingParams, SpawnConfig};
use keel_models::deepseek_v41::engine::{Components, DeepSeekV41EngineSpec};
use keel_models::deepseek_v41::engram::{
    EngramHasher, EngramHostServer, EngramLayoutConfig, EngramRowFormat, EngramTableStore,
};
use keel_render::FinishReason;
use keel_transport::{Fabric, FabricConfig};
use parking_lot::Mutex;

#[path = "../../../tests/support/python.rs"]
mod python;
use python::resolve_vllm_keel_env;

#[derive(Default)]
struct CaptureOutput {
    validate: bool,
    state: Mutex<CaptureState>,
}

#[derive(Default)]
struct CaptureState {
    tokens: Vec<u32>,
    logprobs: Vec<Option<keel_stream::RawTokenLogprob>>,
    finish: Option<FinishReason>,
}

impl Output for CaptureOutput {
    fn waits_for_feedback(&self) -> bool {
        self.validate
    }

    fn append(&self, _epoch: u32, tokens: &[u32]) -> bool {
        self.state.lock().tokens.extend_from_slice(tokens);
        true
    }

    fn append_with_logprobs(
        &self,
        _epoch: u32,
        tokens: &[u32],
        logprobs: &[Option<keel_stream::RawTokenLogprob>],
    ) -> bool {
        let mut st = self.state.lock();
        st.tokens.extend_from_slice(tokens);
        st.logprobs.extend_from_slice(logprobs);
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

fn spawn_python_engine(python_bin: &Path, vllm_keel_dir: &Path, args: &[&str]) -> EngineClient {
    EngineClient::spawn(python_spawn_config(python_bin, vllm_keel_dir, args))
        .expect("spawn Python vllm.keel slave")
}

fn python_spawn_config(python_bin: &Path, vllm_keel_dir: &Path, args: &[&str]) -> SpawnConfig {
    let mut cfg = SpawnConfig::new(python_bin);
    cfg.args.push("-m".into());
    cfg.args.push("vllm.keel".into());
    for arg in args {
        cfg.args.push((*arg).into());
    }
    cfg.env.push((
        "PYTHONPATH".into(),
        vllm_keel_dir.to_string_lossy().into_owned(),
    ));
    if args.contains(&"--no-draft") {
        cfg.env
            .push(("KEEL_DEEPSEEK_V41_REUSABLE_FRONTIER".into(), "1".into()));
    }
    cfg
}

fn make_request(
    id: u64,
    tokens: Vec<u32>,
    max_new: u32,
    stop_token_ids: Vec<u32>,
) -> (Request, Arc<CaptureOutput>) {
    let out = Arc::new(CaptureOutput::default());
    let req = Request {
        id,
        tokens,
        media: Vec::new(),
        sampling: SamplingParams {
            temperature: 0.0,
            seed: 42 + id,
            stop_token_ids,
            ..SamplingParams::default()
        },
        max_new_tokens: max_new,
        priority: 0,
        tenant: b"tenant-py".to_vec(),
        extra: Vec::new(),
        top_logprobs: None,
        output: out.clone(),
    };
    (req, out)
}

const TINY_DSV_CONFIG: &str = r#"{
        "architectures": ["DeepseekV41ForCausalLM"],
        "text_config": {
            "vocab_size": 256,
            "hidden_size": 64,
            "num_hidden_layers": 6,
            "n_mtp_layers": 2,
            "num_attention_heads": 4,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 32,
            "o_lora_rank": 32,
            "o_groups": 1,
            "index_n_heads": 4,
            "index_head_dim": 128,
            "index_topk": 16,
            "candidate_source_layer_id": 1,
            "candidate_block_size": 16,
            "candidate_topk_blocks": 4,
            "sliding_window": 128,
            "max_position_embeddings": 4096,
            "compress_ratios": [0, 1, 1, 2, 2, 2],
            "kv_source_layer_ids": [1, 3],
            "index_source_layer_ids": [1, 3],
            "dspark_target_layer_ids": [2, 4, 6],
            "dspark_markov_rank": 16,
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
                "expert_dtype": "fp4"
            }
        }
    }"#;

#[test]
fn rust_master_python_deepseek_v41_dry_run_e2e() {
    let Some((python_bin, vllm_keel_dir)) = resolve_vllm_keel_env() else {
        return;
    };

    let tmp_dir =
        std::env::temp_dir().join(format!("keel-deepseek-v41-e2e-{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).expect("create temp model dir");
    std::fs::write(tmp_dir.join("config.json"), TINY_DSV_CONFIG).expect("write config.json");

    let tmp_dir_str = tmp_dir.to_string_lossy().into_owned();
    let mut client = spawn_python_engine(
        &python_bin,
        &vllm_keel_dir,
        &[
            "--model-impl",
            "deepseek_v41",
            "--model-path",
            &tmp_dir_str,
            "--dry-run",
            "--no-draft",
            "--page-tokens",
            "64",
            "--max-seqs",
            "4",
            "--max-batch-tokens",
            "256",
            "--available-kv-bytes",
            "16777216",
        ],
    );

    let caps = client.capabilities();
    assert_eq!(caps.engine_name, "vllm-keel-deepseek-v41");
    assert_eq!(caps.kv_kinds.len(), 3);
    assert_eq!(caps.kv_kinds[0].name, "mla_latent");
    assert_eq!(caps.kv_kinds[0].coverage, Coverage::EveryPage);
    assert_eq!(caps.kv_kinds[0].ranks[0].layout, KvLayout::LayerMajor);
    assert_eq!(caps.kv_kinds[1].name, "index_k");
    assert_eq!(caps.kv_kinds[1].coverage, Coverage::EveryPage);
    assert_eq!(caps.kv_kinds[1].ranks[0].layout, KvLayout::LayerMajor);
    assert_eq!(caps.kv_kinds[2].name, "swa_state");
    assert_eq!(caps.kv_kinds[2].coverage, Coverage::Handoff);
    assert_eq!(caps.kv_kinds[2].ranks[0].layout, KvLayout::SlotMajor);

    let fabric = Fabric::new(FabricConfig::default()).expect("fabric");
    let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
    let layouts = Arc::new(Layouts::default());
    keel_models::deepseek_v41::serving::register_packings(&layouts).unwrap();

    let kv_pool = KvPool::alloc_and_attach(
        &fabric,
        cache.as_ref(),
        &layouts,
        &mut client,
        &KvPoolSpec {
            every_page_slots: 0,
            handoff_slots: 4,
            ..KvPoolSpec::default()
        },
    )
    .expect("alloc & attach all 3 DeepSeek V4.1 KV kinds + Prepare");
    assert!(kv_pool.every_page_slots() > 0);

    #[derive(Default)]
    struct ObserveMixed(bool);
    impl keel_engine::ReplicaComponent for ObserveMixed {
        fn name(&self) -> &'static str {
            "observe-mixed"
        }
        fn attach(
            &mut self,
            _: &mut dyn keel_engine::ComponentHost,
        ) -> Result<(), keel_engine::ComponentError> {
            Ok(())
        }
        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
        fn on_submitted(&mut self, batch: &keel_engine::SubmittedStep<'_>) {
            use keel_engine::planning::InputSource;
            self.0 |= batch
                .members
                .iter()
                .any(|m| m.input_source == InputSource::Tokens)
                && batch
                    .members
                    .iter()
                    .any(|m| m.input_source == InputSource::UseLastSampled);
        }
    }
    let mut replica = Replica::builder(
        client,
        kv_pool,
        cache.clone(),
        fabric,
        layouts,
        Box::new(DefaultPolicy {
            lookahead: false,
            prefill_chunk: 3,
            ..Default::default()
        }),
        ReplicaConfig::default(),
    )
    .component(ObserveMixed::default())
    .build()
    .expect("open DeepSeek V4.1 replica");

    let (req, out) = make_request(1, vec![8, 9, 10], 4, Vec::new());
    replica.submit(req).expect("submit deepseek_v41 req1");
    let outputs = drive_until(&mut replica, Duration::from_secs(10), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished { id: 1, outputs, .. } => Some(outputs),
            Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
            _ => None,
        })
    });
    assert_eq!(outputs, 4);
    assert_eq!(out.state.lock().tokens, vec![11, 12, 13, 14]);
    assert_eq!(out.state.lock().finish, Some(FinishReason::Length));

    let (req2, out2) = make_request(2, vec![8, 9, 10], 8, vec![12]);
    replica.submit(req2).expect("submit deepseek_v41 req2");
    let reason2 = drive_until(&mut replica, Duration::from_secs(10), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished { id: 2, reason, .. } => Some(reason),
            Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
            _ => None,
        })
    });
    assert_eq!(reason2, FinishReason::Stop);
    assert_eq!(out2.state.lock().tokens, vec![11, 12]);

    // Retry from a nonempty prefix after the Python slave already hit Length.
    use keel_stream::Feedback;
    assert!(
        replica
            .engine_client_mut()
            .unwrap()
            .registration()
            .cache
            .supports_handoff
    );
    let (mut request, _) = make_request(3, vec![8, 9, 10], 4, Vec::new());
    let output = Arc::new(CaptureOutput {
        validate: true,
        ..CaptureOutput::default()
    });
    request.output = output.clone();
    replica.submit(request).unwrap();
    for (attempt, expected) in [vec![11, 12, 13, 14], vec![13, 14]].into_iter().enumerate() {
        drive_until(&mut replica, Duration::from_secs(10), |replica, notices| {
            assert!(
                !notices
                    .iter()
                    .any(|n| matches!(n, Notice::Failed { .. } | Notice::Finished { .. })),
                "{notices:?}"
            );
            replica.next_output_deadline()
        });
        let mut state = output.state.lock();
        assert_eq!(std::mem::take(&mut state.tokens), expected);
        assert_eq!(state.finish.take(), Some(FinishReason::Length));
        drop(state);
        if attempt == 0 {
            replica.feedback(
                3,
                Feedback::Retry {
                    req: 3,
                    epoch: 1,
                    from: 2,
                },
            );
        } else {
            replica.feedback(3, Feedback::Done { req: 3 });
        }
    }
    drive_until(&mut replica, Duration::from_secs(10), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished {
                id: 3, outputs: 4, ..
            } => Some(()),
            Notice::Failed { error, .. } => panic!("{error}"),
            _ => None,
        })
    });
    assert_eq!(replica.retry_stats().discarded_tokens, 2);

    // The short request enters Decode while the long request has a second prompt chunk.
    let (short, a) = make_request(4, vec![20, 21, 22], 3, Vec::new());
    let (long, b) = make_request(5, vec![30, 31, 32, 33, 34, 35], 2, Vec::new());
    replica.submit(short).unwrap();
    replica.submit(long).unwrap();
    let mut finished = Vec::new();
    drive_until(&mut replica, Duration::from_secs(10), |_, notices| {
        for notice in notices {
            match notice {
                Notice::Finished { id, .. } => finished.push(id),
                Notice::Failed { error, .. } => panic!("{error}"),
                _ => {}
            }
        }
        (finished.len() == 2).then_some(())
    });
    assert!(replica.component_mut::<ObserveMixed>().unwrap().0);
    assert_eq!(a.state.lock().tokens, [23, 24, 25]);
    assert_eq!(b.state.lock().tokens, [36, 37]);

    // The producer has sampled a token at an odd C2 cursor. A new child
    // must resume with its own predecessor history and sampling budget.
    assert!(
        replica
            .capabilities()
            .reusable(keel_engine_protocol::KindId(2))
    );
    let (parent, _) = make_request(6, vec![31, 32, 33], 2, Vec::new());
    replica.prefill(parent).unwrap();
    let handoff = drive_until(&mut replica, Duration::from_secs(10), |_, notices| {
        notices.into_iter().find_map(|event| match event {
            Notice::Handoff { handoff, .. } => Some(handoff),
            Notice::Failed { error, .. } => panic!("{error}"),
            Notice::Dead { reason, .. } => panic!("{reason:?}"),
            _ => None,
        })
    });
    assert_eq!(handoff.tail_pages.len(), 2);
    drop(handoff);
    let (child, out) = make_request(7, vec![31, 32, 33, 71, 72], 3, Vec::new());
    replica.submit(child).unwrap();
    drive_until(&mut replica, Duration::from_secs(10), |_, notices| {
        notices.into_iter().find_map(|event| match event {
            Notice::Finished { id: 7, .. } => Some(()),
            Notice::Failed { error, .. } => panic!("{error}"),
            Notice::Dead { reason, .. } => panic!("{reason:?}"),
            _ => None,
        })
    });
    assert_eq!(cache.checkpoint_grants(), 1);
    assert_eq!(out.state.lock().tokens, [73, 74, 75]);
    cache.check_invariants().unwrap();

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn rust_master_shared_engram_host_and_two_python_deepseek_v41_replicas_with_vision_prefetch_e2e() {
    let Some((python_bin, vllm_keel_dir)) = resolve_vllm_keel_env() else {
        return;
    };

    let engram_cfg = EngramLayoutConfig {
        layer_ids: vec![1, 3],
        num_embeddings: vec![2048, 2048],
        max_ngram_size: 4,
        n_heads: 2,
        head_dim: 64,
        engram_vocab_size: 200,
        compressed_vocab_size: 128,
        pad_token_id: 0,
        dead_token_ids: vec![250],
        token_map: (0..256).map(|i| i % 128).collect(),
        multipliers: vec![vec![11, 23, 37, 53], vec![13, 29, 41, 59]],
    };
    let store = Arc::new(EngramTableStore::synthetic(
        EngramHasher::from_config(engram_cfg).expect("engram hasher"),
        2,
    ));
    let engram_uds =
        std::env::temp_dir().join(format!("keel-engram-3proc-e2e-{}.sock", std::process::id()));
    let engram_server = EngramHostServer::start(&engram_uds, store).expect("start engram host");

    let tmp_dir = std::env::temp_dir().join(format!(
        "keel-deepseek-v41-3proc-e2e-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&tmp_dir).expect("create temp model dir");
    let cfg_json = r#"{
        "architectures": ["DeepseekV41ForCausalLM"],
        "text_config": {
            "vocab_size": 256,
            "hidden_size": 64,
            "num_hidden_layers": 6,
            "n_mtp_layers": 2,
            "num_attention_heads": 4,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 32,
            "o_lora_rank": 32,
            "o_groups": 1,
            "index_n_heads": 4,
            "index_head_dim": 128,
            "index_topk": 16,
            "candidate_source_layer_id": 1,
            "candidate_block_size": 16,
            "candidate_topk_blocks": 4,
            "sliding_window": 128,
            "max_position_embeddings": 4096,
            "compress_ratios": [0, 1, 1, 2, 2, 2],
            "kv_source_layer_ids": [1, 3],
            "index_source_layer_ids": [1, 3],
            "dspark_target_layer_ids": [2, 4, 6],
            "dspark_markov_rank": 16,
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
                "expert_dtype": "fp4"
            }
        }
    }"#;
    std::fs::write(tmp_dir.join("config.json"), cfg_json).expect("write config.json");
    let tmp_dir_str = tmp_dir.to_string_lossy().into_owned();

    let open_deepseek_v41_replica = |enable_vision: bool, prefill_chunk: u32| -> Replica {
        let mut args = vec![
            "--model-impl",
            "deepseek_v41",
            "--model-path",
            &tmp_dir_str,
            "--dry-run",
            "--page-tokens",
            "64",
            "--max-seqs",
            "4",
            "--max-batch-tokens",
            "256",
            "--available-kv-bytes",
            "16777216",
        ];
        if enable_vision {
            args.push("--enable-vision");
        }
        let mut client = spawn_python_engine(&python_bin, &vllm_keel_dir, &args);
        let fabric = Fabric::new(FabricConfig::default()).expect("fabric");
        let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
        let layouts = Arc::new(Layouts::default());
        keel_models::deepseek_v41::serving::register_packings(&layouts).unwrap();
        let spec = DeepSeekV41EngineSpec {
            engram_uds: Some(engram_uds.clone()),
            engram_format: EngramRowFormat::PackedFp8E8m0,
            engram_staging_bytes: 4 << 20,
            enable_vision,
            media_buffer_bytes: 1 << 20,
        };
        let mut components = Components::new(
            &spec,
            Some(
                keel_models::deepseek_v41::engram::EngramHostClient::connect(&engram_uds).unwrap(),
            ),
        );
        components.bind(&mut client).unwrap();
        let kv_pool = KvPool::alloc_and_attach(
            &fabric,
            cache.as_ref(),
            &layouts,
            &mut client,
            &KvPoolSpec {
                every_page_slots: 0,
                handoff_slots: 4,
                ..KvPoolSpec::default()
            },
        )
        .expect("attach 3-kind KV pool");
        let builder = Replica::builder(
            client,
            kv_pool,
            cache,
            fabric,
            layouts,
            Box::new(DefaultPolicy {
                prefill_chunk,
                lookahead: true,
                ..Default::default()
            }),
            ReplicaConfig::default(),
        );
        components
            .build(builder)
            .expect("open replica with components")
    };

    let mut rep_prefill = open_deepseek_v41_replica(true, 6);
    let mut rep_decode = open_deepseek_v41_replica(false, 64);

    let media_id = [0x77u8; 16];
    rep_prefill
        .port_mut::<dyn keel_engine::MediaPort>()
        .unwrap()
        .register(MediaPixels {
            media_id,
            width: 28,
            height: 28,
            grid_h: 2,
            grid_w: 2,
            rgb8: vec![200u8; 28 * 28 * 3],
        });
    let mut prompt = vec![10, 11];
    prompt.extend(std::iter::repeat_n(250u32, 8));
    prompt.extend_from_slice(&[20, 21]);
    let (mut req1, out1) = make_request(1, prompt, 3, Vec::new());
    req1.media.push(MediaInput {
        span: (2, 10),
        digest: media_id,
    });
    rep_prefill
        .submit(req1)
        .expect("submit multimodal chunked req1");

    let outputs1 = drive_until(&mut rep_prefill, Duration::from_secs(10), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished { id: 1, outputs, .. } => Some(outputs),
            Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
            _ => None,
        })
    });
    assert_eq!(outputs1, 3);
    assert_eq!(out1.state.lock().tokens, vec![22, 23, 24]);

    rep_prefill.poll();

    let (stats1, _) = rep_prefill
        .engine_client_mut()
        .unwrap()
        .ext_call("workspace_stats", serde_json::json!({}), &[])
        .expect("workspace_stats rep1");
    assert!(
        stats1["engram_steps_consumed"].as_u64().unwrap() >= 4,
        "expected >= 4 Engram steps consumed (2 chunked prefill + 2 decode), got {stats1}"
    );
    assert!(
        stats1["engram_last_rows_sum"].as_f64().unwrap() > 0.0,
        "expected non-zero dequantized Engram rows from shared Rust Host Engine, got {stats1}"
    );
    assert_eq!(
        stats1["vision_spans_injected"].as_u64().unwrap(),
        2,
        "expected 2 split vision chunks injected across chunked prefill, got {stats1}"
    );
    assert_eq!(
        stats1["vision_stats"]["prefetch_count"].as_u64().unwrap(),
        1
    );
    assert_eq!(stats1["vision_stats"]["cache_hits"].as_u64().unwrap(), 2);

    let (req2, out2) = make_request(2, vec![30, 31, 32], 3, Vec::new());
    rep_decode
        .submit(req2)
        .expect("submit text req2 on replica 2");
    let outputs2 = drive_until(&mut rep_decode, Duration::from_secs(10), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished { id: 2, outputs, .. } => Some(outputs),
            Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
            _ => None,
        })
    });
    assert_eq!(outputs2, 3);
    assert_eq!(out2.state.lock().tokens, vec![33, 34, 35]);

    let (stats2, _) = rep_decode
        .engine_client_mut()
        .unwrap()
        .ext_call("workspace_stats", serde_json::json!({}), &[])
        .expect("workspace_stats rep2");
    assert!(stats2["engram_steps_consumed"].as_u64().unwrap() >= 3);
    assert!(stats2["engram_last_rows_sum"].as_f64().unwrap() > 0.0);
    assert!(
        stats2["vision_stats"].is_null(),
        "Decode-only replica must NOT load Vision tower"
    );

    drop(rep_prefill);
    drop(rep_decode);
    engram_server.stop();
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn rust_master_engram_with_spec_draft_verify_python_deepseek_v41_e2e() {
    for fused in [false, true] {
        exercise_engram_verify(fused);
    }
}

fn exercise_engram_verify(fused: bool) {
    let Some((python_bin, vllm_keel_dir)) = resolve_vllm_keel_env() else {
        return;
    };

    let engram_cfg = EngramLayoutConfig {
        layer_ids: vec![1, 3],
        num_embeddings: vec![2048, 2048],
        max_ngram_size: 4,
        n_heads: 2,
        head_dim: 64,
        engram_vocab_size: 200,
        compressed_vocab_size: 128,
        pad_token_id: 0,
        dead_token_ids: Vec::new(),
        token_map: (0..256).map(|i| i % 128).collect(),
        multipliers: vec![vec![11, 23, 37, 53], vec![13, 29, 41, 59]],
    };
    let store = Arc::new(EngramTableStore::synthetic(
        EngramHasher::from_config(engram_cfg).expect("engram hasher"),
        1,
    ));
    let engram_uds =
        std::env::temp_dir().join(format!("keel-engram-spec-e2e-{}.sock", std::process::id()));
    let engram_server = EngramHostServer::start(&engram_uds, store).expect("start engram host");

    let tmp_dir =
        std::env::temp_dir().join(format!("keel-deepseek-v41-spec-e2e-{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).expect("create temp model dir");
    let cfg_json = r#"{
        "architectures": ["DeepseekV41ForCausalLM"],
        "text_config": {
            "vocab_size": 256,
            "hidden_size": 64,
            "num_hidden_layers": 6,
            "n_mtp_layers": 2,
            "num_attention_heads": 4,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 32,
            "o_lora_rank": 32,
            "o_groups": 1,
            "index_n_heads": 4,
            "index_head_dim": 128,
            "index_topk": 16,
            "candidate_source_layer_id": 1,
            "candidate_block_size": 16,
            "candidate_topk_blocks": 4,
            "sliding_window": 128,
            "max_position_embeddings": 4096,
            "compress_ratios": [0, 1, 1, 2, 2, 2],
            "kv_source_layer_ids": [1, 3],
            "index_source_layer_ids": [1, 3],
            "dspark_target_layer_ids": [2, 4, 6],
            "dspark_markov_rank": 16,
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
                "expert_dtype": "fp4"
            }
        }
    }"#;
    std::fs::write(tmp_dir.join("config.json"), cfg_json).expect("write config.json");
    let tmp_dir_str = tmp_dir.to_string_lossy().into_owned();

    let mut spawn = python_spawn_config(
        &python_bin,
        &vllm_keel_dir,
        &[
            "--model-impl",
            "deepseek_v41",
            "--model-path",
            &tmp_dir_str,
            "--dry-run",
            "--page-tokens",
            "64",
            "--max-seqs",
            "4",
            "--max-batch-tokens",
            "256",
            "--available-kv-bytes",
            "16777216",
        ],
    );
    spawn.env.push((
        "KEEL_DEEPSEEK_V41_FUSED_SPEC_FAST".into(),
        if fused { "1" } else { "0" }.into(),
    ));
    let mut client = EngineClient::spawn(spawn).unwrap();
    assert_eq!(
        client
            .capabilities()
            .has_feature(keel_engine_protocol::FUSED_SPEC_FAST_FEATURE),
        fused
    );
    let fabric = Fabric::new(FabricConfig::default()).expect("fabric");
    let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
    let layouts = Arc::new(Layouts::default());
    keel_models::deepseek_v41::serving::register_packings(&layouts).unwrap();
    let spec = DeepSeekV41EngineSpec {
        engram_uds: Some(engram_uds.clone()),
        engram_format: EngramRowFormat::PackedFp8E8m0,
        engram_staging_bytes: 4 << 20,
        enable_vision: false,
        media_buffer_bytes: 0,
    };
    let mut components = Components::new(
        &spec,
        Some(keel_models::deepseek_v41::engram::EngramHostClient::connect(&engram_uds).unwrap()),
    );
    components.bind(&mut client).unwrap();
    let kv_pool = KvPool::alloc_and_attach(
        &fabric,
        cache.as_ref(),
        &layouts,
        &mut client,
        &KvPoolSpec {
            every_page_slots: 0,
            handoff_slots: 4,
            ..KvPoolSpec::default()
        },
    )
    .expect("attach KV pool");

    let builder = Replica::builder(
        client,
        kv_pool,
        cache,
        fabric,
        layouts,
        Box::new(DefaultPolicy {
            spec_width: 2,
            lookahead: true,
            ..Default::default()
        }),
        ReplicaConfig::default(),
    );
    let mut replica = components
        .build(builder)
        .expect("open replica with EngramComponent + spec_width=2");

    // Prompt [10, 11, 12] -> prefill emits 13, then SpecDraft(2) + SpecVerify(2) emits [14, 15, 16]
    // and [17, 18, 19] (7 total tokens, exercising at least 2 SpecVerify steps with Engram KENG).
    let (req, out) = make_request(1, vec![10, 11, 12], 7, Vec::new());
    replica.submit(req).expect("submit spec+engram req");
    let outputs = drive_until(&mut replica, Duration::from_secs(10), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished { id: 1, outputs, .. } => Some(outputs),
            Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
            _ => None,
        })
    });
    assert_eq!(outputs, 7);
    assert_eq!(out.state.lock().tokens, vec![13, 14, 15, 16, 17, 18, 19]);

    let (stats, _) = replica
        .engine_client_mut()
        .unwrap()
        .ext_call("workspace_stats", serde_json::json!({}), &[])
        .expect("workspace_stats");
    // The fused worker owns Decode lookups. Split Verify consumes two
    // additional host-gathered records for the same output sequence.
    let consumed = stats["engram_steps_consumed"].as_u64().unwrap();
    if fused {
        assert_eq!(consumed, 1, "only Prefill should use host staging");
    } else {
        assert!(consumed >= 3, "missing host Verify lookups: {stats}");
    }
    assert!(
        stats["engram_last_rows_sum"].as_f64().unwrap() > 0.0,
        "expected non-zero staged Engram rows, got {stats}"
    );

    // A final pending sample must coexist with a peer that can verify a full draft.
    let (short, short_out) = make_request(2, vec![20, 21, 22], 2, vec![]);
    let (long, long_out) = make_request(3, vec![30, 31, 32], 7, vec![]);
    replica.submit(short).unwrap();
    replica.submit(long).unwrap();
    let mut finished = Vec::new();
    drive_until(&mut replica, Duration::from_secs(10), |_, notices| {
        for n in notices {
            match n {
                Notice::Finished {
                    id,
                    outputs,
                    reason,
                    ..
                } => {
                    assert_eq!(reason, FinishReason::Length);
                    finished.push((id, outputs));
                }
                Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
                _ => {}
            }
        }
        (finished.len() == 2).then_some(())
    });
    finished.sort_unstable();
    assert_eq!(finished, [(2, 2), (3, 7)]);
    assert_eq!(short_out.state.lock().tokens, [23, 24]);
    assert_eq!(long_out.state.lock().tokens, [33, 34, 35, 36, 37, 38, 39]);

    drop(replica);
    engram_server.stop();
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn rust_master_python_deepseek_v41_logprobs_and_thinking_budget_e2e() {
    let Some((python_bin, vllm_keel_dir)) = resolve_vllm_keel_env() else {
        return;
    };

    let tmp_dir = std::env::temp_dir().join(format!(
        "keel_deepseek_v41_lp_think_e2e_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).expect("mkdir tmp_dir");
    let cfg_json = r#"{
        "architectures": ["DeepseekV41ForCausalLM"],
        "text_config": {
            "vocab_size": 256,
            "hidden_size": 64,
            "num_hidden_layers": 6,
            "n_mtp_layers": 2,
            "num_attention_heads": 4,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 32,
            "o_lora_rank": 32,
            "o_groups": 1,
            "index_n_heads": 4,
            "index_head_dim": 128,
            "index_topk": 16,
            "candidate_source_layer_id": 1,
            "candidate_block_size": 16,
            "candidate_topk_blocks": 4,
            "sliding_window": 128,
            "max_position_embeddings": 4096,
            "compress_ratios": [0, 1, 1, 2, 2, 2],
            "kv_source_layer_ids": [1, 3],
            "index_source_layer_ids": [1, 3],
            "dspark_target_layer_ids": [2, 4, 6],
            "dspark_markov_rank": 16,
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
                "expert_dtype": "fp4"
            }
        }
    }"#;
    std::fs::write(tmp_dir.join("config.json"), cfg_json).expect("write config.json");
    let tmp_dir_str = tmp_dir.to_string_lossy().into_owned();

    let mut client = spawn_python_engine(
        &python_bin,
        &vllm_keel_dir,
        &[
            "--model-impl",
            "deepseek_v41",
            "--model-path",
            &tmp_dir_str,
            "--dry-run",
            "--page-tokens",
            "64",
            "--max-seqs",
            "4",
            "--max-batch-tokens",
            "256",
            "--available-kv-bytes",
            "16777216",
        ],
    );
    let fabric = Fabric::new(FabricConfig::default()).expect("fabric");
    let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
    let layouts = Arc::new(Layouts::default());
    keel_models::deepseek_v41::serving::register_packings(&layouts).unwrap();
    let kv_pool = KvPool::alloc_and_attach(
        &fabric,
        cache.as_ref(),
        &layouts,
        &mut client,
        &KvPoolSpec {
            every_page_slots: 0,
            handoff_slots: 4,
            ..KvPoolSpec::default()
        },
    )
    .expect("attach KV pool");

    let mut replica = Replica::open(
        client,
        kv_pool,
        cache,
        fabric,
        layouts,
        Box::new(DefaultPolicy {
            lookahead: false,
            ..Default::default()
        }),
        ReplicaConfig::default(),
    )
    .expect("open replica");

    let out = Arc::new(CaptureOutput::default());
    let extra = keel_models::deepseek_v41::serving_codec::DeepSeekV41EngineExtra {
        starts_in_reasoning: true,
        thinking_end_token_id: Some(77),
        thinking_budget: Some(2),
        ..Default::default()
    }
    .to_bytes()
    .unwrap();
    replica
        .submit(Request {
            id: 42,
            tokens: vec![10, 11, 12],
            media: Vec::new(),
            sampling: SamplingParams {
                temperature: 0.0,
                seed: 7,
                ..SamplingParams::default()
            },
            max_new_tokens: 4,
            priority: 0,
            tenant: b"tenant-lp".to_vec(),
            extra,
            top_logprobs: Some(3),
            output: out.clone(),
        })
        .expect("submit logprobs+thinking_budget req");

    let outputs = drive_until(&mut replica, Duration::from_secs(10), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished {
                id: 42, outputs, ..
            } => Some(outputs),
            Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
            _ => None,
        })
    });
    assert_eq!(outputs, 4);
    let st = out.state.lock();
    assert_eq!(st.tokens.len(), 4);
    // Token index 2 (3rd generated token, right after 2 thinking tokens) must be forced to 77.
    assert_eq!(
        st.tokens[2], 77,
        "expected forced </think> at budget=2: {:?}",
        st.tokens
    );
    assert_eq!(
        st.logprobs.len(),
        4,
        "expected 1:1 KLP1 logprobs for all 4 tokens"
    );
    for lp in &st.logprobs {
        let lp = lp.as_ref().expect("expected Some(RawTokenLogprob)");
        assert!(lp.logprob.is_finite());
        assert_eq!(lp.top_logprobs.len(), 3);
    }

    drop(st);
    drop(replica);
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn python_resident_profiles_release_cached_images_before_decode() {
    use keel_engine::MediaComponent;
    use keel_engine_protocol::VISION_BATCH_V1;
    let Some((python, repo)) = resolve_vllm_keel_env() else {
        return;
    };
    let dir =
        std::env::temp_dir().join(format!("keel-deepseek-v41-profiles-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), TINY_DSV_CONFIG).unwrap();
    let mut spawn = SpawnConfig::new(python);
    spawn
        .env
        .push(("PYTHONPATH".into(), repo.to_string_lossy().into_owned()));
    spawn
        .env
        .push(("KEEL_DEEPSEEK_V41_ELASTIC_PD".into(), "1".into()));
    spawn.args = [
        "-m", "vllm.keel", "--model-impl", "deepseek_v41", "--model-path",
        dir.to_str().unwrap(), "--dry-run", "--no-draft", "--enable-vision",
        "--page-tokens", "64", "--max-seqs", "4", "--max-batch-tokens", "256",
        "--available-kv-bytes", "16777216", "--config-json",
        r#"{"elastic_initial_role":"consume","prefill_max_rows":256,"decode_max_rows":64,"prefill_max_members":2,"decode_max_members":4}"#,
    ].into_iter().map(String::from).collect();
    let mut client = EngineClient::spawn(spawn).unwrap();
    let fabric = Fabric::new(FabricConfig::default()).unwrap();
    let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
    let layouts = Arc::new(Layouts::default());
    keel_models::deepseek_v41::serving::register_packings(&layouts).unwrap();
    let mut components = Components::new(
        &DeepSeekV41EngineSpec {
            enable_vision: true,
            media_buffer_bytes: 1 << 20,
            ..Default::default()
        },
        None,
    );
    components.bind(&mut client).unwrap();
    let pool = KvPool::alloc_and_attach(
        &fabric,
        cache.as_ref(),
        &layouts,
        &mut client,
        &KvPoolSpec {
            every_page_slots: 0,
            handoff_slots: 4,
            ..Default::default()
        },
    )
    .unwrap();
    let mut r = components
        .build(Replica::builder(
            client,
            pool,
            cache,
            fabric,
            layouts,
            Box::new(DefaultPolicy::default()),
            ReplicaConfig::default(),
        ))
        .unwrap();
    r.component_mut::<MediaComponent>()
        .unwrap()
        .enable_reuse(1024, |_| Some(64));
    let query = |r: &mut Replica| {
        r.engine_client_mut()
            .unwrap()
            .ext_call(
                "profile_activation",
                serde_json::json!({"profile": {}}),
                &[],
            )
            .unwrap()
            .0
    };
    let initial = query(&mut r);
    assert_eq!(initial["profile_generation"], 1);
    // The CPU runner cannot attest a CUDA graph.
    r.initialize_profiles(true, (256, 2), (64, 4), false)
        .unwrap();
    assert!(!r.registration_capabilities().has_feature(VISION_BATCH_V1));
    let timeout = Duration::from_secs(10);
    let mut handoff = None;
    let mut prompt = vec![10, 11];
    prompt.extend([250; 8]);
    prompt.extend([20, 21]);
    for (decode, generation) in [(false, 3), (true, 4)] {
        drive_until(&mut r, timeout, |r, _| {
            if r.quiescent() && r.start_profile_change(decode).unwrap() {
                return Some(());
            }
            None
        });
        drive_until(&mut r, timeout, |r, _| {
            r.poll_profile_change().unwrap().then_some(())
        });
        let view = query(&mut r);
        assert_eq!(view["profile_generation"], generation);
        assert_eq!(view["mapping_generation"], initial["mapping_generation"]);
        assert_eq!(view["limits"]["members"], r.free_seq_slots());
        assert_eq!(view["limits"]["rows"], r.capabilities().max_batch_tokens);
        assert_eq!(
            r.registration_capabilities().has_feature(VISION_BATCH_V1),
            !decode
        );
        assert!(r.submit(make_request(99, vec![1, 2], 2, vec![]).0).is_err());
        if !decode {
            r.component_mut::<MediaComponent>()
                .unwrap()
                .reserve(
                    1,
                    vec![MediaPixels {
                        media_id: [7; 16],
                        width: 28,
                        height: 28,
                        grid_h: 2,
                        grid_w: 2,
                        rgb8: vec![200; 28 * 28 * 3],
                    }],
                )
                .unwrap();
            drive_until(&mut r, timeout, |r, _| {
                r.component_mut::<MediaComponent>()
                    .unwrap()
                    .ready(1)
                    .unwrap()
                    .then_some(())
            });
            let media = r.component_mut::<MediaComponent>().unwrap();
            media.release(1);
            assert!(media.reserve_cached(2, vec![[7; 16]]));
            let (mut req, _) = make_request(2, prompt.clone(), 3, vec![]);
            req.media.push(MediaInput {
                span: (2, 10),
                digest: [7; 16],
            });
            r.prefill(req).unwrap();
            handoff = Some(drive_until(&mut r, timeout, |_, notices| {
                notices.into_iter().find_map(|n| match n {
                    Notice::Handoff { handoff, .. } => Some(handoff),
                    Notice::Failed { error, .. } => panic!("{error}"),
                    Notice::Dead { reason, .. } => panic!("{reason:?}"),
                    _ => None,
                })
            }));
            r.component_mut::<MediaComponent>().unwrap().release(2);
        }
    }
    let (req, out) = make_request(2, prompt, 3, vec![]);
    let handoff = handoff.unwrap();
    let first_token = handoff.first_token;
    r.resume(handoff, req).unwrap();
    drive_until(&mut r, timeout, |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished { .. } => Some(()),
            Notice::Failed { error, .. } => panic!("{error}"),
            Notice::Dead { reason, .. } => panic!("{reason:?}"),
            _ => None,
        })
    });
    assert_eq!(out.state.lock().tokens.first(), Some(&first_token));
    r.shutdown(true);
    std::fs::remove_dir_all(dir).unwrap();
}
