use std::fs;
use std::io;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc as std_mpsc;
use std::thread;
use std::time::{Duration, Instant};

use keel_engine::SessionDriver as EngineClient;
use keel_engine::{
    DefaultPolicy, Domain, HostPool, HostPoolConfig, KvBacking, KvPool, KvPoolSpec, Layouts,
    LocalCache, Replica, ReplicaConfig,
};
use keel_engine_mock::{MockConfig, run_slave_conn};
use keel_engine_protocol::{ClientConfig, KindId, SlaveListener};
use keel_gateway::{
    HttpConfig, HttpServer, MediaStash, PreprocessWorker, PreprocessWorkerSource, ReqIdGenerator,
    ResponseStreamMux, RouterBridge,
};
use keel_link::{EndpointOpts, Link, LinkConfig};
use keel_models::deepseek_v41::engram::{
    EngramHasher, EngramHostServer, EngramLayoutConfig, EngramTableStore,
};
use keel_models::deepseek_v41::serving::{
    DeepSeekV41GatewayConfig, DeepSeekV41GatewayHandler, DeepSeekV41OutputFactory,
    DeepSeekV41VllmSlaveConfig, extract_model_hint, launch_vllm_deepseek_v41_replica,
};
use keel_models::deepseek_v41::serving_codec::DeepSeekV41PreprocessHandler;
use keel_models::deepseek_v41::{DeepseekV41, Policy, tokens};
use keel_multithread::{LaneConfig, Pool, PoolConfig};
use keel_node::{
    HostPoolAttachment, ManagedReplicaSpec, NodeMaster, NodeMasterConfig, NodeMasterSource,
    StreamOutputFactory,
};
use keel_qos::QosPolicy;
use keel_router::wire::PreprocessWorkerInfo;
use keel_router::{
    CacheDomain, CacheTier, ReplicaRole, Router, RouterConfig, RouterEndpoint, RouterSource, TierId,
};
use keel_runtime::sync::oneshot;
use keel_runtime::{Cx, Flow, LoopConfig, Registrar, Runtime, Source};
use keel_stream::StreamConfig;
use keel_transport::{Fabric, FabricConfig, HostOpts};
use serde_json::{Value, json};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

// ---------------------------------------------------------------------------
// Synthetic DeepSeek V4.1 checkpoint + pure-Rust PNG / base64 helpers
// ---------------------------------------------------------------------------

const SYNTH_IMAGE_TOKEN_ID: u32 = 261;
const SYNTH_VOCAB_SIZE: u32 = 272;

fn write_synthetic_deepseek_v41_checkpoint() -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "keel-deepseek-v41-serving-e2e-{}-{}",
        std::process::id(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).expect("create synthetic checkpoint dir");

    // Standard GPT-2 ByteLevel 256-byte single-char vocab: IDs 0..94 are printable ASCII '!'..'~'.
    let mut bs: Vec<u8> = (b'!'..=b'~')
        .chain(0xa1u8..=0xacu8)
        .chain(0xaeu8..=0xffu8)
        .collect();
    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut vocab = serde_json::Map::new();
    for (idx, &cp) in cs.iter().enumerate() {
        let ch = char::from_u32(cp).unwrap();
        vocab.insert(ch.to_string(), json!(idx));
    }

    // Place END_THINK at the final vocab slot (271) so Python dry-run `(tok + 1) % 272` wraps
    // from the non-thinking prompt tail `</think>` directly into printable ASCII tokens 0, 1, 2, ...
    let specials = [
        tokens::BOS,       // 256
        tokens::EOS,       // 257
        tokens::THINK,     // 258
        tokens::ASSISTANT, // 259
        tokens::DSML,      // 260
        tokens::IMAGE,     // 261
        tokens::SYSTEM,    // 262
        tokens::USER,      // 263
        tokens::REMINDER,  // 264
        "<｜action｜>",    // 265
        "<｜query｜>",     // 266
        "<｜authority｜>", // 267
        "<｜domain｜>",    // 268
        "<｜title｜>",     // 269
        "<｜read_url｜>",  // 270
        tokens::END_THINK, // 271
    ];
    assert_eq!(256 + specials.len() as u32, SYNTH_VOCAB_SIZE);

    let added_tokens: Vec<Value> = specials
        .iter()
        .enumerate()
        .map(|(i, content)| {
            json!({
                "id": 256 + i as u32,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            })
        })
        .collect();

    let tokenizer_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": false
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": true,
            "trim_offsets": true,
            "use_regex": true
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": []
        }
    });

    // Compatible with both Rust `DeepseekV41::load` and Python `vllm.keel --model-impl deepseek_v41 --dry-run`.
    let config_json = json!({
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "bos_token_id": 256,
        "eos_token_id": 257,
        "image_token_id": SYNTH_IMAGE_TOKEN_ID,
        "text_config": {
            "vocab_size": SYNTH_VOCAB_SIZE,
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
        },
        "vision_config": {
            "patch_size": 14,
            "downsample_ratio": 2,
            "max_image_tokens": 64,
            "min_pixels": 784,
            "max_wh_ratio": 4.0
        }
    });

    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&config_json).unwrap(),
    )
    .expect("write config.json");
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec(&tokenizer_json).unwrap(),
    )
    .expect("write tokenizer.json");
    dir
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn adler32(bytes: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in bytes {
        s1 = (s1 + u32::from(b)) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    (s2 << 16) | s1
}

fn push_png_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(data);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn tiny_png_rgb(width: u32, height: u32, rgb: [u8; 3]) -> Vec<u8> {
    let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    push_png_chunk(&mut png, *b"IHDR", &ihdr);

    let mut row = Vec::with_capacity(1 + (width as usize) * 3);
    row.push(0);
    for _ in 0..width {
        row.extend_from_slice(&rgb);
    }
    let mut raw = Vec::with_capacity(row.len() * (height as usize));
    for _ in 0..height {
        raw.extend_from_slice(&row);
    }
    let len = u16::try_from(raw.len()).expect("tiny PNG fits in single deflate block");
    let mut zlib = Vec::with_capacity(2 + 5 + raw.len() + 4);
    zlib.extend_from_slice(&[0x78, 0x01, 0x01]);
    zlib.extend_from_slice(&len.to_le_bytes());
    zlib.extend_from_slice(&(!len).to_le_bytes());
    zlib.extend_from_slice(&raw);
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());
    push_png_chunk(&mut png, *b"IDAT", &zlib);
    push_png_chunk(&mut png, *b"IEND", &[]);
    png
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0];
        let b1 = *chunk.get(1).unwrap_or(&0);
        let b2 = *chunk.get(2).unwrap_or(&0);
        out.push(TABLE[(b0 >> 2) as usize] as char);
        out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(b2 & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

// ---------------------------------------------------------------------------
// HTTP/1.1 test client helpers
// ---------------------------------------------------------------------------

#[path = "support/http.rs"]
mod http;
#[path = "support/large_tools.rs"]
mod large_tools;
#[path = "serving_e2e/master_migration.rs"]
mod master_migration;
#[path = "support/schema_limits.rs"]
mod schema_limits;
use http::{ChildGuard, http_request, reserve_free_port, wait_http_status};

// ---------------------------------------------------------------------------
// NodeMasterSource wrapper for registration readiness + post-test telemetry
// ---------------------------------------------------------------------------

struct InspectableNodeSource {
    inner: NodeMasterSource,
    registered: Arc<AtomicBool>,
    stats_tx: Option<std_mpsc::Sender<Vec<Value>>>,
}

impl InspectableNodeSource {
    fn new(
        master: NodeMaster,
        registered: Arc<AtomicBool>,
        stats_tx: Option<std_mpsc::Sender<Vec<Value>>>,
    ) -> Self {
        Self {
            inner: NodeMasterSource::new(master),
            registered,
            stats_tx,
        }
    }
}

impl Source for InspectableNodeSource {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn attach(&mut self, reg: &mut Registrar<'_>) -> io::Result<()> {
        self.inner.attach(reg)
    }

    fn drive(&mut self, cx: &mut Cx<'_>) -> Flow {
        let flow = self.inner.drive(cx);
        if self.inner.inner().is_registered() {
            self.registered.store(true, Ordering::Release);
        }
        flow
    }

    fn detach(&mut self, reg: &mut Registrar<'_>) {
        if let Some(tx) = self.stats_tx.take() {
            let master = self.inner.inner_mut();
            let mut replica_ids = master.replica_ids();
            replica_ids.sort();
            let mut stats = Vec::with_capacity(replica_ids.len());
            for rid in replica_ids {
                if let Some(rep) = master.replica_mut(rid)
                    && let Some(client) = rep.engine_client_mut()
                    && let Ok((val, _)) = client.ext_call("workspace_stats", json!({}), &[])
                {
                    stats.push(val);
                }
            }
            let _ = tx.send(stats);
        }
        self.inner.detach(reg);
    }
}

fn wait_registered(flags: &[&AtomicBool], timeout: Duration) {
    let deadline = Instant::now() + timeout;
    while flags.iter().any(|f| !f.load(Ordering::Acquire)) {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for NodeMaster registration"
        );
        thread::sleep(Duration::from_millis(5));
    }
}

// ---------------------------------------------------------------------------
// Mock engine helper
// ---------------------------------------------------------------------------

fn spawn_mock_engine_client(cfg: MockConfig) -> EngineClient {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let path = PathBuf::from(format!(
        "/tmp/keel-deepseek-v41-mock-{}-{id}.sock",
        std::process::id()
    ));
    let _ = fs::remove_file(&path);
    let listener = SlaveListener::bind(&path).expect("bind mock UDS listener");
    let cleanup = path.clone();
    thread::spawn(move || {
        if let Ok(conn) = listener.accept() {
            let _ = run_slave_conn(cfg, conn);
        }
        let _ = fs::remove_file(&cleanup);
    });
    EngineClient::connect(&path, ClientConfig::default()).expect("connect mock engine client")
}

#[allow(clippy::too_many_arguments)]
fn build_mock_replica(
    cfg: MockConfig,
    fabric: &Arc<Fabric>,
    layouts: &Arc<Layouts>,
    local_cache: &Arc<LocalCache>,
    every_page_slots: u32,
    handoff_slots: u32,
    role: ReplicaRole,
    tier: Option<TierId>,
    ep_name: &str,
) -> ManagedReplicaSpec {
    let mut client = spawn_mock_engine_client(cfg);
    let caps = client.capabilities().clone();
    let kv_pool = KvPool::alloc_and_attach(
        fabric,
        local_cache.as_ref(),
        layouts,
        &mut client,
        &KvPoolSpec {
            prefill_available_kv_bytes: None,
            decode_available_kv_bytes: None,
            elastic_base_slots: None,
            memory: Default::default(),
            every_page_slots,
            boundary_slots: 0,
            handoff_slots,
            align: 64,
            backing: KvBacking::default(),
            next_pool: None,
        },
    )
    .expect("alloc and attach mock KvPool");

    let mut slots_per_kind = vec![every_page_slots];
    if caps.kv_kinds.len() > 1 {
        slots_per_kind.push(handoff_slots);
    }

    let replica = Replica::open(
        client,
        kv_pool,
        local_cache.clone(),
        fabric.clone(),
        layouts.clone(),
        Box::new(DefaultPolicy {
            lookahead: false,
            ..Default::default()
        }),
        ReplicaConfig {
            decode_pages: 4,
            grant_pages: 4,
            grow_watermark: 1,
            next_pool: None,
        },
    )
    .expect("open mock Replica");

    ManagedReplicaSpec {
        replica,
        role,
        tier,
        ep_name: ep_name.into(),
        slots_per_kind,
        role_rebuilder: None,
        cold_rebuilder: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_mock_replica_with_vision(
    cfg: MockConfig,
    fabric: &Arc<Fabric>,
    layouts: &Arc<Layouts>,
    local_cache: &Arc<LocalCache>,
    every_page_slots: u32,
    handoff_slots: u32,
    role: ReplicaRole,
    tier: Option<TierId>,
    ep_name: &str,
    enable_vision: bool,
) -> ManagedReplicaSpec {
    let mut client = spawn_mock_engine_client(cfg);
    let caps = client.capabilities().clone();
    let kv_pool = KvPool::alloc_and_attach(
        fabric,
        local_cache.as_ref(),
        layouts,
        &mut client,
        &KvPoolSpec {
            prefill_available_kv_bytes: None,
            decode_available_kv_bytes: None,
            elastic_base_slots: None,
            memory: Default::default(),
            every_page_slots,
            boundary_slots: 0,
            handoff_slots,
            align: 64,
            backing: KvBacking::default(),
            next_pool: None,
        },
    )
    .expect("alloc and attach mock KvPool");

    let mut slots_per_kind = vec![every_page_slots];
    if caps.kv_kinds.len() > 1 {
        slots_per_kind.push(handoff_slots);
    }

    let mut builder = Replica::builder(
        client,
        kv_pool,
        local_cache.clone(),
        fabric.clone(),
        layouts.clone(),
        Box::new(DefaultPolicy {
            lookahead: false,
            ..Default::default()
        }),
        ReplicaConfig {
            decode_pages: 4,
            grant_pages: 4,
            grow_watermark: 1,
            next_pool: None,
        },
    );
    if enable_vision {
        builder = builder.component(keel_engine::MediaComponent::new(1 << 20));
    }
    let replica = builder.build().expect("build mock Replica");

    ManagedReplicaSpec {
        replica,
        role,
        tier,
        ep_name: ep_name.into(),
        slots_per_kind,
        role_rebuilder: None,
        cold_rebuilder: None,
    }
}

#[path = "../../../tests/support/python.rs"]
mod python;
use python::resolve_vllm_keel_env;

fn remove_dir_quiet(path: &Path) {
    let _ = fs::remove_dir_all(path);
}

// ---------------------------------------------------------------------------
// Test 1: Pure-Rust full HTTP-to-SSE PD stack with keel-engine-mock
// ---------------------------------------------------------------------------

#[test]
fn deepseek_v41_full_http_to_sse_pd_stack_with_mock_engines() {
    let rdma = std::env::var_os("KEEL_REQUIRE_RDMA").is_some();
    let nics: Vec<_> = if rdma {
        std::env::var("KEEL_TEST_NICS")
            .unwrap_or_else(|_| "auto".into())
            .split(',')
            .map(String::from)
            .collect()
    } else {
        vec![]
    };
    let make_fabric = |name| {
        keel_node::connect::build_fabric(
            None,
            name,
            rdma.then_some("127.0.0.1:0"),
            rdma,
            &nics,
            false,
        )
        .expect("create mock node fabric")
    };
    let ckpt_dir = write_synthetic_deepseek_v41_checkpoint();
    let model_id = "deepseek-v4.1-mock-e2e".to_owned();
    let model = Arc::new(
        DeepseekV41::load(
            &ckpt_dir,
            Policy {
                id: model_id.clone(),
                ..Policy::default()
            },
        )
        .expect("load synthetic DeepseekV41"),
    );

    // Restrict mock output tokens to printable ASCII byte IDs (0..94) so output never
    // collides with synthetic control token IDs (256..272).
    let mock_cfg = MockConfig {
        model_id: model_id.clone(),
        page_tokens: 4,
        vocab_size: SYNTH_VOCAB_SIZE,
        sample_vocab: Some(94),
        max_seqs: 8,
        max_batch_tokens: 256,
        max_queue_depth: 2,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        ..MockConfig::default()
    };
    let mock_caps = mock_cfg.capabilities();
    let domain = Domain::of(&mock_caps);
    let cache_domain = CacheDomain::from_capabilities(&mock_caps);

    let mt_pool = Pool::new(PoolConfig {
        threads: 2,
        lanes: vec![LaneConfig::new("preprocess"), LaneConfig::new("stream")],
        ..PoolConfig::default()
    })
    .expect("create multithread pool");
    let preprocess_lane = mt_pool.lane("preprocess").unwrap();
    let stream_lane = mt_pool.lane("stream").unwrap();

    let link = Link::new_runtime(LinkConfig {
        name: "deepseek-v41-mock-cluster".into(),
        ..LinkConfig::default()
    })
    .expect("create runtime Link");
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let pp_ep = link
        .endpoint("preprocess", EndpointOpts::default())
        .unwrap();
    let p_ep = link.endpoint("node-p", EndpointOpts::default()).unwrap();
    let d_ep = link.endpoint("node-d", EndpointOpts::default()).unwrap();
    let gw_ep = link.endpoint("gateway", EndpointOpts::default()).unwrap();

    // 1. Router<QosPolicy>
    let router_svc = RouterEndpoint::new(
        Router::new(QosPolicy::default(), RouterConfig::default()).with_usage_policy(
            keel_models::deepseek_v41::billing::Billing::open(
                keel_models::deepseek_v41::billing::NAMESPACE,
                &model_id,
                keel_router::PhysicalNamespace::Request,
                keel_models::deepseek_v41::billing::BillingConfig {
                    accept_body_salt: true,
                    block_tokens: 4,
                    basis: keel_models::deepseek_v41::billing::BillingBasis::History,
                    ..Default::default()
                },
            )
            .unwrap(),
        ),
        link.clone(),
        router_ep,
    );

    // 2. PreprocessWorker<DeepSeekV41PreprocessHandler>
    let pp_handler = Arc::new(DeepSeekV41PreprocessHandler::new(
        model.clone(),
        domain.clone(),
        link.name().to_owned(),
        mt_pool.clone(),
        preprocess_lane.clone(),
    ));
    let pp_stash = Arc::new(MediaStash::new(8 << 20));
    let pp_worker = PreprocessWorker::new(
        link.name().to_owned(),
        pp_ep,
        mt_pool.clone(),
        preprocess_lane,
        pp_handler,
        pp_stash,
    );

    // 3. Prefill NodeMaster with Fabric("deepseek-v41-mock-p") + LocalWarm HostPool + HostHandoffStaging
    let (p_fabric, p_addr) = make_fabric("deepseek-v41-mock-p");
    let p_layouts = Arc::new(Layouts::default());
    let p_cache = Arc::new(LocalCache::new(domain.clone()));
    let p_host_pool = HostPool::alloc_with_config(
        &p_fabric,
        p_cache.as_ref(),
        &p_layouts,
        &mock_caps,
        &HostPoolConfig {
            slots: 16,
            handoff_staging_slots: 4,
            opts: HostOpts::default(),
            align: 64,
            next_pool: None,
        },
    )
    .expect("alloc LocalWarm HostPool + HostHandoffStaging");
    let p_spec = build_mock_replica(
        mock_cfg.clone(),
        &p_fabric,
        &p_layouts,
        &p_cache,
        32,
        8,
        ReplicaRole::Prefill,
        None,
        "p0",
    );
    let output_factory: Arc<dyn StreamOutputFactory> =
        Arc::new(DeepSeekV41OutputFactory::new(model));
    let mut node_p = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-p".into(),
            heartbeat_interval: Duration::from_millis(100),
            stream_config: StreamConfig {
                min_tokens: 1,
                flush: Duration::from_millis(5),
                first_token_immediate: true,
                max_retries: 0,
            },
            preprocess_info: Some(PreprocessWorkerInfo {
                ep_name: "preprocess".into(),
                models: vec![model_id.clone()],
                cpu_cores: 4,
                stash_capacity_bytes: 8 << 20,
            }),
            ..NodeMasterConfig::new(router_addr, p_addr)
        },
        link.clone(),
        p_ep,
        p_fabric.clone(),
        p_layouts,
        &mt_pool,
        stream_lane.clone(),
        output_factory.clone(),
        vec![HostPoolAttachment {
            pool: p_host_pool,
            tier: CacheTier::HostLocal,
            domain: cache_domain,
            slots_per_kind: vec![(KindId(0), 16)],
            handoff_staging_slots: 4,
            scope: keel_router::StorageScope::Local,
        }],
        vec![p_spec],
    )
    .expect("create Prefill NodeMaster");

    // 4. Decode NodeMaster with Fabric("deepseek-v41-mock-d") + DeepSeekV41OutputFactory
    let (d_fabric, d_addr) = make_fabric("deepseek-v41-mock-d");
    let d_layouts = Arc::new(Layouts::default());
    let d_cache = Arc::new(LocalCache::new(domain));
    let d_spec = build_mock_replica(
        mock_cfg,
        &d_fabric,
        &d_layouts,
        &d_cache,
        32,
        8,
        ReplicaRole::Decode,
        Some(TierId::new("fast")),
        "d0",
    );
    let mut node_d = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-d".into(),
            heartbeat_interval: Duration::from_millis(100),
            stream_config: StreamConfig {
                min_tokens: 1,
                flush: Duration::from_millis(5),
                first_token_immediate: true,
                max_retries: 0,
            },
            ..NodeMasterConfig::new(router_addr, d_addr)
        },
        link.clone(),
        d_ep,
        d_fabric.clone(),
        d_layouts,
        &mt_pool,
        stream_lane,
        output_factory,
        Vec::new(),
        vec![d_spec],
    )
    .expect("create Decode NodeMaster");

    node_p.start_register().expect("start_register node_p");
    node_d.start_register().expect("start_register node_d");

    // 5. Gateway ResponseStreamMux + RouterBridge + DeepSeekV41GatewayHandler + HttpServer
    let (mux, mux_source) = ResponseStreamMux::new(link.clone(), gw_ep);
    let router_bridge = RouterBridge::new(mux.clone(), router_addr, Duration::from_secs(10));
    let gw_handler = Arc::new(DeepSeekV41GatewayHandler::from_router(
        DeepSeekV41GatewayConfig::new(vec![model_id.clone()], TierId::new("fast")),
        Arc::new(ReqIdGenerator::new(1)),
        router_bridge,
    ));
    let http_server = HttpServer::bind(HttpConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        ..HttpConfig::default()
    })
    .expect("bind HttpServer");
    let http_addr = http_server.local_addr();

    // 6. Attach all sources to keel-runtime
    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("cluster-loop"))
        .add_loop(LoopConfig::thread("gateway-loop"))
        .build()
        .expect("build Runtime");
    let mut loops = rt.loops();
    let cluster_loop = loops.next().unwrap().clone();
    let gw_loop = loops.next().unwrap().clone();

    let link_source = link
        .runtime_source(|_, _| Flow::Idle)
        .expect("link runtime source");
    let link_handle = cluster_loop.attach(link_source);
    let router_handle =
        cluster_loop.attach(RouterSource::new(router_svc, Duration::from_millis(5)));
    let pp_handle = cluster_loop.attach(PreprocessWorkerSource::new(
        pp_worker,
        Duration::from_secs(60),
        Duration::ZERO,
    ));
    let p_reg = Arc::new(AtomicBool::new(false));
    let d_reg = Arc::new(AtomicBool::new(false));
    let p_handle = cluster_loop.attach(InspectableNodeSource::new(node_p, p_reg.clone(), None));
    let d_handle = cluster_loop.attach(InspectableNodeSource::new(node_d, d_reg.clone(), None));

    let mux_handle = gw_loop.attach(mux_source);
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let srv_handle = gw_loop.spawn_local(move || async move {
        let _ = http_server
            .serve(
                gw_handler,
                Box::pin(async move {
                    let _ = stop_rx.await;
                }),
            )
            .await;
    });

    wait_registered(&[p_reg.as_ref(), d_reg.as_ref()], Duration::from_secs(10));

    // A. GET /health
    let health = http_request(http_addr, "GET", "/health", &[], None);
    assert_eq!(health.status, 200);
    let health_json: Value = serde_json::from_slice(&health.body).unwrap();
    assert_eq!(health_json["status"], "ok");

    // B. GET /v1/models
    let models = http_request(http_addr, "GET", "/v1/models", &[], None);
    assert_eq!(models.status, 200);
    let models_json: Value = serde_json::from_slice(&models.body).unwrap();
    assert_eq!(models_json["object"], "list");
    assert_eq!(models_json["data"][0]["id"], model_id);

    // C. POST /v1/messages/count_tokens
    let count_body = serde_json::to_vec(&json!({
        "model": model_id,
        "messages": [{"role": "user", "content": "Hello DeepSeek V4.1!"}]
    }))
    .unwrap();
    let count_resp = http_request(
        http_addr,
        "POST",
        "/v1/messages/count_tokens",
        &[],
        Some(&count_body),
    );
    assert_eq!(count_resp.status, 200, "body: {}", count_resp.body_text());
    let count_json: Value = serde_json::from_slice(&count_resp.body).unwrap();
    assert!(
        count_json["input_tokens"].as_u64().unwrap() > 0,
        "expected positive input_tokens, got {count_json}"
    );

    // D. POST /v1/chat/completions (stream: true)
    let chat_stream_body = serde_json::to_vec(&json!({
        "model": model_id,
        "stream": true,
        "thinking": {"type": "disabled"},
        "max_tokens": 6,
        "messages": [{"role": "user", "content": "Say hello in streaming mode."}]
    }))
    .unwrap();
    let chat_sse = http_request(
        http_addr,
        "POST",
        "/v1/chat/completions",
        &[("x-keel-tier", "fast"), ("x-keel-tenant", "tenant-mock")],
        Some(&chat_stream_body),
    );
    assert_eq!(chat_sse.status, 200, "body: {}", chat_sse.body_text());
    assert!(
        chat_sse
            .header("content-type")
            .unwrap_or("")
            .contains("text/event-stream"),
        "expected SSE content-type"
    );
    let sse_text = chat_sse.body_text();
    let mut streamed_content = String::new();
    let mut saw_finish = false;
    let mut saw_done = false;
    for line in sse_text.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            saw_done = true;
            continue;
        }
        let frame: Value = serde_json::from_str(data).expect("valid OpenAI SSE JSON frame");
        assert_eq!(frame["object"], "chat.completion.chunk");
        if let Some(choice) = frame["choices"].as_array().and_then(|c| c.first()) {
            if let Some(text) = choice["delta"]["content"].as_str() {
                streamed_content.push_str(text);
            }
            if !choice["finish_reason"].is_null() {
                saw_finish = true;
            }
        }
    }
    assert!(
        !streamed_content.is_empty(),
        "expected non-empty Chat SSE content:\n{sse_text}"
    );
    assert!(saw_finish, "missing finish_reason in Chat SSE:\n{sse_text}");
    assert!(saw_done, "missing data: [DONE] in Chat SSE:\n{sse_text}");

    // E. POST /v1/chat/completions (stream: false)
    let chat_json_body = serde_json::to_vec(&json!({
        "model": model_id,
        "stream": false,
        "thinking": {"type": "disabled"},
        "max_tokens": 6,
        "messages": [{"role": "user", "content": "Say hello in JSON mode."}]
    }))
    .unwrap();
    let chat_resp = http_request(
        http_addr,
        "POST",
        "/v1/chat/completions",
        &[("x-keel-tenant", "tenant-mock")],
        Some(&chat_json_body),
    );
    assert_eq!(chat_resp.status, 200, "body: {}", chat_resp.body_text());
    let chat_json: Value = serde_json::from_slice(&chat_resp.body).unwrap();
    assert_eq!(chat_json["object"], "chat.completion");
    let content = chat_json["choices"][0]["message"]["content"]
        .as_str()
        .expect("choices[0].message.content string");
    assert!(
        !content.is_empty(),
        "expected non-empty JSON content: {chat_json}"
    );

    // Same text and tenant, distinct history partitions across the P/D handoff.
    for (salt, repeated) in [("one", false), ("two", false), ("one", true)] {
        let mut body: Value = serde_json::from_slice(&chat_json_body).unwrap();
        body["billing-salt"] = json!(salt);
        let reply = http_request(
            http_addr,
            "POST",
            "/v1/chat/completions",
            &[("x-keel-tenant", "tenant-mock")],
            Some(&serde_json::to_vec(&body).unwrap()),
        );
        assert_eq!(reply.status, 200, "{}", reply.body_text());
        let response: Value = serde_json::from_slice(&reply.body).unwrap();
        let usage = &response["usage"];
        let cached = usage["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap();
        let prompt = usage["prompt_tokens"].as_u64().unwrap();
        assert!(prompt >= 4);
        assert_eq!(cached, if repeated { prompt / 4 * 4 } else { 0 });
    }

    // F. POST /v1/messages (Anthropic SSE)
    let anth_body = serde_json::to_vec(&json!({
        "model": model_id,
        "stream": true,
        "thinking": {"type": "disabled"},
        "max_tokens": 6,
        "messages": [{"role": "user", "content": "Hello Anthropic surface."}]
    }))
    .unwrap();
    let anth_resp = http_request(
        http_addr,
        "POST",
        "/v1/messages",
        &[("anthropic-version", "2023-06-01")],
        Some(&anth_body),
    );
    assert_eq!(anth_resp.status, 200, "body: {}", anth_resp.body_text());
    let anth_text = anth_resp.body_text();
    assert!(
        anth_text.contains("event: message_start"),
        "missing message_start:\n{anth_text}"
    );
    assert!(
        anth_text.contains("event: content_block_delta"),
        "missing content_block_delta:\n{anth_text}"
    );
    assert!(
        anth_text.contains("event: message_stop"),
        "missing message_stop:\n{anth_text}"
    );

    if rdma {
        let transferred = [p_fabric, d_fabric]
            .iter()
            .flat_map(|fabric| fabric.metrics())
            .filter(|(key, _)| matches!(key.as_str(), "net.read.bytes" | "net.write.bytes"))
            .map(|(_, bytes)| bytes)
            .sum::<f64>();
        assert!(
            transferred > 0.0,
            "expected network traffic during P/D handoff"
        );
        eprintln!("RDMA mock P/D transferred {transferred} bytes");
    }

    // Clean shutdown
    let _ = stop_tx.send(());
    drop(srv_handle);
    mux_handle.detach();
    p_handle.detach();
    d_handle.detach();
    pp_handle.detach();
    router_handle.detach();
    link_handle.detach();
    rt.shutdown();
    remove_dir_quiet(&ckpt_dir);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TwoTurnTopology {
    Hybrid,
    DirectPd,
    StagedPd,
}

type RouterQueryFn = Box<dyn FnOnce(&Router<QosPolicy>) + Send>;

struct InspectableRouterSource {
    inner: RouterSource<QosPolicy>,
    queries: std_mpsc::Receiver<RouterQueryFn>,
    active: Arc<AtomicU64>,
}

impl InspectableRouterSource {
    fn new(
        inner: RouterSource<QosPolicy>,
        queries: std_mpsc::Receiver<RouterQueryFn>,
        active: Arc<AtomicU64>,
    ) -> Self {
        Self {
            inner,
            queries,
            active,
        }
    }
}

impl Source for InspectableRouterSource {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn attach(&mut self, reg: &mut Registrar<'_>) -> io::Result<()> {
        self.inner.attach(reg)
    }

    fn drive(&mut self, cx: &mut Cx<'_>) -> Flow {
        let flow = self.inner.drive(cx);
        let router = self.inner.inner().router();
        self.active
            .store(router.active_count() as u64, Ordering::Release);
        while let Ok(f) = self.queries.try_recv() {
            f(router);
        }
        flow
    }

    fn detach(&mut self, reg: &mut Registrar<'_>) {
        self.inner.detach(reg);
    }
}

fn run_two_turn_physical_sealing_case(
    label: &str,
    topology: TwoTurnTopology,
    billing_block_tokens: Option<u32>,
    max_tokens: u32,
    every_page_slots: u32,
    with_media: bool,
) {
    let make_fabric = |name: &str| {
        keel_node::connect::build_fabric(None, name, None, false, &[], false)
            .expect("create mock node fabric")
    };
    let ckpt_dir = write_synthetic_deepseek_v41_checkpoint();
    let model_id = format!("deepseek-v4.1-seal-{label}");
    let model = Arc::new(
        DeepseekV41::load(
            &ckpt_dir,
            Policy {
                id: model_id.clone(),
                ..Policy::default()
            },
        )
        .expect("load synthetic DeepseekV41"),
    );

    let page_tokens = 4u32;
    let mock_cfg = MockConfig {
        model_id: model_id.clone(),
        page_tokens,
        vocab_size: SYNTH_VOCAB_SIZE,
        sample_vocab: Some(94),
        max_seqs: 8,
        max_batch_tokens: 512,
        max_queue_depth: 2,
        has_boundary: false,
        has_handoff: topology != TwoTurnTopology::Hybrid,
        support_spec: false,
        extra_features: if with_media {
            vec![keel_engine_protocol::VISION_BATCH_V1.into()]
        } else {
            Vec::new()
        },
        ..MockConfig::default()
    };
    let mock_caps = mock_cfg.capabilities();
    let domain = Domain::of(&mock_caps);
    let cache_domain = CacheDomain::from_capabilities(&mock_caps);

    let mt_pool = Pool::new(PoolConfig {
        threads: 2,
        lanes: vec![LaneConfig::new("preprocess"), LaneConfig::new("stream")],
        ..PoolConfig::default()
    })
    .expect("create multithread pool");
    let preprocess_lane = mt_pool.lane("preprocess").unwrap();
    let stream_lane = mt_pool.lane("stream").unwrap();

    let link = Link::new_runtime(LinkConfig {
        name: format!("deepseek-v41-seal-{label}"),
        ..LinkConfig::default()
    })
    .expect("create runtime Link");
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let pp_ep = link
        .endpoint("preprocess", EndpointOpts::default())
        .unwrap();
    let p_ep = link.endpoint("node-p", EndpointOpts::default()).unwrap();
    let gw_ep = link.endpoint("gateway", EndpointOpts::default()).unwrap();

    let mut qos = QosPolicy::default();
    if topology == TwoTurnTopology::StagedPd {
        qos.handoff_lead = keel_router::LeadStepHandoffPolicy::post_prefill();
    }
    let mut router = Router::new(
        qos,
        RouterConfig {
            min_gather_tokens: 0,
            ..RouterConfig::default()
        },
    );
    if let Some(block_tokens) = billing_block_tokens {
        router = router.with_usage_policy(
            keel_models::deepseek_v41::billing::Billing::open(
                keel_models::deepseek_v41::billing::NAMESPACE,
                &model_id,
                keel_router::PhysicalNamespace::Request,
                keel_models::deepseek_v41::billing::BillingConfig {
                    accept_body_salt: true,
                    block_tokens,
                    basis: keel_models::deepseek_v41::billing::BillingBasis::History,
                    ..Default::default()
                },
            )
            .unwrap(),
        );
    }
    let router_svc = RouterEndpoint::new(router, link.clone(), router_ep);

    let pp_handler = Arc::new(DeepSeekV41PreprocessHandler::new(
        model.clone(),
        domain.clone(),
        link.name().to_owned(),
        mt_pool.clone(),
        preprocess_lane.clone(),
    ));
    let pp_handler_check = pp_handler.clone();
    let pp_stash = Arc::new(MediaStash::new(8 << 20));
    let pp_worker = PreprocessWorker::new(
        link.name().to_owned(),
        pp_ep,
        mt_pool.clone(),
        preprocess_lane,
        pp_handler,
        pp_stash,
    );

    let output_factory: Arc<dyn StreamOutputFactory> =
        Arc::new(DeepSeekV41OutputFactory::new(model.clone()));

    let (p_fabric, p_addr) = make_fabric(&format!("deepseek-v41-seal-p-{label}"));
    let p_layouts = Arc::new(Layouts::default());
    let p_cache = Arc::new(LocalCache::new(domain.clone()));
    let p_host_pools = if topology == TwoTurnTopology::Hybrid {
        Vec::new()
    } else {
        let p_host_pool = HostPool::alloc_with_config(
            &p_fabric,
            p_cache.as_ref(),
            &p_layouts,
            &mock_caps,
            &HostPoolConfig {
                slots: 32,
                handoff_staging_slots: 8,
                opts: HostOpts::default(),
                align: 64,
                next_pool: None,
            },
        )
        .expect("alloc HostPool");
        vec![HostPoolAttachment {
            pool: p_host_pool,
            tier: CacheTier::HostLocal,
            domain: cache_domain.clone(),
            slots_per_kind: vec![(KindId(0), 32)],
            handoff_staging_slots: 8,
            scope: keel_router::StorageScope::Local,
        }]
    };
    let p_spec = build_mock_replica_with_vision(
        mock_cfg.clone(),
        &p_fabric,
        &p_layouts,
        &p_cache,
        every_page_slots,
        if topology == TwoTurnTopology::Hybrid {
            0
        } else {
            8
        },
        if topology == TwoTurnTopology::Hybrid {
            ReplicaRole::Hybrid
        } else {
            ReplicaRole::Prefill
        },
        if topology == TwoTurnTopology::Hybrid {
            Some(TierId::new("fast"))
        } else {
            None
        },
        "p0",
        with_media,
    );
    let mut node_p = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-p".into(),
            heartbeat_interval: Duration::from_millis(100),
            stream_config: StreamConfig {
                min_tokens: 1,
                flush: Duration::from_millis(5),
                first_token_immediate: true,
                max_retries: 0,
            },
            preprocess_info: Some(PreprocessWorkerInfo {
                ep_name: "preprocess".into(),
                models: vec![model_id.clone()],
                cpu_cores: 4,
                stash_capacity_bytes: 8 << 20,
            }),
            ..NodeMasterConfig::new(router_addr, p_addr)
        },
        link.clone(),
        p_ep,
        p_fabric,
        p_layouts,
        &mt_pool,
        stream_lane.clone(),
        output_factory.clone(),
        p_host_pools,
        vec![p_spec],
    )
    .expect("create primary NodeMaster");
    node_p.start_register().expect("start_register node_p");

    let mut d_reg_opt = None;
    let mut node_d_opt = None;
    if topology != TwoTurnTopology::Hybrid {
        let d_ep = link.endpoint("node-d", EndpointOpts::default()).unwrap();
        let (d_fabric, d_addr) = make_fabric(&format!("deepseek-v41-seal-d-{label}"));
        let d_layouts = Arc::new(Layouts::default());
        let d_cache = Arc::new(LocalCache::new(domain.clone()));
        let d_spec = build_mock_replica(
            mock_cfg,
            &d_fabric,
            &d_layouts,
            &d_cache,
            every_page_slots,
            8,
            ReplicaRole::Decode,
            Some(TierId::new("fast")),
            "d0",
        );
        let mut node_d = NodeMaster::new(
            NodeMasterConfig {
                control_ep: "node-d".into(),
                heartbeat_interval: Duration::from_millis(100),
                stream_config: StreamConfig {
                    min_tokens: 1,
                    flush: Duration::from_millis(5),
                    first_token_immediate: true,
                    max_retries: 0,
                },
                ..NodeMasterConfig::new(router_addr, d_addr)
            },
            link.clone(),
            d_ep,
            d_fabric,
            d_layouts,
            &mt_pool,
            stream_lane,
            output_factory,
            Vec::new(),
            vec![d_spec],
        )
        .expect("create Decode NodeMaster");
        node_d.start_register().expect("start_register node_d");
        d_reg_opt = Some(Arc::new(AtomicBool::new(false)));
        node_d_opt = Some(node_d);
    }

    let (mux, mux_source) = ResponseStreamMux::new(link.clone(), gw_ep);
    let router_bridge = RouterBridge::new(mux.clone(), router_addr, Duration::from_secs(10));
    let gw_handler = Arc::new(DeepSeekV41GatewayHandler::from_router(
        DeepSeekV41GatewayConfig::new(vec![model_id.clone()], TierId::new("fast")),
        Arc::new(ReqIdGenerator::new(1)),
        router_bridge,
    ));
    let http_server = HttpServer::bind(HttpConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        ..HttpConfig::default()
    })
    .expect("bind HttpServer");
    let http_addr = http_server.local_addr();

    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("cluster-loop"))
        .add_loop(LoopConfig::thread("gateway-loop"))
        .build()
        .expect("build Runtime");
    let mut loops = rt.loops();
    let cluster_loop = loops.next().unwrap().clone();
    let gw_loop = loops.next().unwrap().clone();

    let link_source = link
        .runtime_source(|_, _| Flow::Idle)
        .expect("link runtime source");
    let link_handle = cluster_loop.attach(link_source);
    let (query_tx, query_rx) = std_mpsc::channel::<RouterQueryFn>();
    let router_active = Arc::new(AtomicU64::new(0));
    let router_handle = cluster_loop.attach(InspectableRouterSource::new(
        RouterSource::new(router_svc, Duration::from_millis(5)),
        query_rx,
        router_active.clone(),
    ));
    let pp_handle = cluster_loop.attach(PreprocessWorkerSource::new(
        pp_worker,
        Duration::from_secs(60),
        Duration::ZERO,
    ));
    let p_reg = Arc::new(AtomicBool::new(false));
    let p_handle = cluster_loop.attach(InspectableNodeSource::new(node_p, p_reg.clone(), None));
    let d_handle = node_d_opt.map(|node_d| {
        cluster_loop.attach(InspectableNodeSource::new(
            node_d,
            d_reg_opt.as_ref().unwrap().clone(),
            None,
        ))
    });

    let mux_handle = gw_loop.attach(mux_source);
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let srv_handle = gw_loop.spawn_local(move || async move {
        let _ = http_server
            .serve(
                gw_handler,
                Box::pin(async move {
                    let _ = stop_rx.await;
                }),
            )
            .await;
    });

    if let Some(ref d_reg) = d_reg_opt {
        wait_registered(&[p_reg.as_ref(), d_reg.as_ref()], Duration::from_secs(10));
    } else {
        wait_registered(&[p_reg.as_ref()], Duration::from_secs(10));
    }

    // Turn 1: prompt length is NOT page-aligned so the first generated page straddles prompt+decode.
    let turn1_content = if with_media {
        let png = tiny_png_rgb(28, 28, [70, 125, 190]);
        let url = format!("data:image/png;base64,{}", base64_encode(&png));
        // Place the image at the end of the user turn so its token span intersects the mixed
        // prompt+decode page (right before <ASSISTANT></think>).
        json!([
            {"type": "text", "text": "A"},
            {"type": "image_url", "image_url": {"url": url}}
        ])
    } else {
        json!("Hello!")
    };
    let turn1_body = serde_json::to_vec(&json!({
        "model": model_id,
        "stream": false,
        "thinking": {"type": "disabled"},
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": turn1_content}]
    }))
    .unwrap();
    let turn1_resp = http_request(
        http_addr,
        "POST",
        "/v1/chat/completions",
        &[("x-keel-tier", "fast"), ("x-keel-tenant", "tenant-seal")],
        Some(&turn1_body),
    );
    assert_eq!(
        turn1_resp.status,
        200,
        "[{label}] turn1: {}",
        turn1_resp.body_text()
    );
    let turn1_json: Value = serde_json::from_slice(&turn1_resp.body).unwrap();
    let assistant_reply = turn1_json["choices"][0]["message"]["content"]
        .as_str()
        .expect("turn1 assistant content")
        .to_owned();
    let turn1_prompt_tokens = turn1_json["usage"]["prompt_tokens"].as_u64().unwrap() as u32;
    let turn1_completion_tokens = turn1_json["usage"]["completion_tokens"].as_u64().unwrap() as u32;
    assert_eq!(
        turn1_completion_tokens, max_tokens,
        "[{label}] expected full generation"
    );
    assert_ne!(
        turn1_prompt_tokens % page_tokens,
        0,
        "[{label}] choose non-aligned turn1 prompt ({turn1_prompt_tokens}) to cover mixed prompt+decode page"
    );

    // Wait for Turn 1's terminal SealRange + FinishLease to settle on the router.
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let (done_tx, done_rx) = std_mpsc::channel();
        query_tx
            .send(Box::new(move |r| {
                let _ = done_tx.send(r.active_count());
            }))
            .unwrap();
        router_handle.wake();
        if done_rx.recv_timeout(Duration::from_secs(2)).unwrap() == 0 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "[{label}] timed out waiting for Turn 1 lease teardown"
        );
        thread::sleep(Duration::from_millis(5));
    }

    // Build Turn 2 fresh prompt tokens + physical keys via the real DeepSeekV41PreprocessHandler
    // and verify Router's ClusterCache has EVERY sealed physical key through floor((P + g - 1) / B)
    // byte-for-byte!
    let turn2_body_json = json!({
        "model": model_id,
        "stream": false,
        "thinking": {"type": "disabled"},
        "max_tokens": 4,
        "messages": [
            {"role": "user", "content": turn1_content},
            {"role": "assistant", "content": assistant_reply},
            {"role": "user", "content": "Follow up question."}
        ]
    });
    let expected_confirmed_tokens = turn1_prompt_tokens + turn1_completion_tokens - 1;
    let expected_sealed_pages = expected_confirmed_tokens / page_tokens;
    assert!(
        expected_sealed_pages > turn1_prompt_tokens / page_tokens,
        "[{label}] expected generated pages beyond prompt"
    );

    let check_stash = MediaStash::new(1 << 20);
    let turn2_bytes = serde_json::to_vec(&turn2_body_json).unwrap();
    let keel_gateway::PreprocessOutcome::Job(turn2_job) =
        keel_gateway::PreprocessHandler::preprocess(
            pp_handler_check.as_ref(),
            keel_gateway::PreprocessInput {
                trace_id: 0,
                key_hints: Default::default(),
                req_id: keel_router::ReqId(99_999),
                surface: keel_protocol::Surface::Chat,
                headers: Vec::new(),
                body: turn2_bytes.clone(),
                tier: TierId::new("fast"),
                priority: 0,
                tenant: b"tenant-seal".to_vec(),
                billing: Default::default(),
                ingress: keel_router::IngressReturn {
                    proc_name: "check".into(),
                    ep_id: 1,
                    link_addr: None,
                },
            },
            &check_stash,
            "check",
        )
        .expect("preprocess turn2 chat")
    else {
        panic!("[{label}] expected PreprocessOutcome::Job");
    };
    let expected_router_keys: Vec<keel_router::PageKey> = turn2_job
        .page_keys
        .iter()
        .take(expected_sealed_pages as usize)
        .copied()
        .collect();
    assert_eq!(expected_router_keys.len(), expected_sealed_pages as usize);
    if with_media {
        let prompt_full_tokens = (turn1_prompt_tokens / page_tokens) * page_tokens;
        assert!(
            turn2_job
                .media_spans
                .iter()
                .any(|m| m.end_token > prompt_full_tokens),
            "[{label}] expected prompt media span ({:?}) to intersect mixed prompt+decode page starting at {prompt_full_tokens} (prompt={turn1_prompt_tokens})",
            turn2_job.media_spans
        );
    }

    let (hit_tx, hit_rx) = std_mpsc::channel();
    let dom_check = cache_domain.clone();
    let keys_check = expected_router_keys.clone();
    query_tx
        .send(Box::new(move |r| {
            let hit = r.cache().query_prefix(&dom_check, &keys_check, &[], None);
            let _ = hit_tx.send(hit.usable_pages);
        }))
        .unwrap();
    router_handle.wake();
    let physical_hit_pages = hit_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(
        physical_hit_pages, expected_sealed_pages,
        "[{label}] Router ClusterCache must contain ALL {expected_sealed_pages} sealed physical pages (prompt+generated) byte-for-byte matching fresh Turn 2 keys"
    );

    // Send Turn 2 over HTTP and verify end-to-end cache hit behavior!
    let turn2_resp = http_request(
        http_addr,
        "POST",
        "/v1/chat/completions",
        &[("x-keel-tier", "fast"), ("x-keel-tenant", "tenant-seal")],
        Some(&serde_json::to_vec(&turn2_body_json).unwrap()),
    );
    assert_eq!(
        turn2_resp.status,
        200,
        "[{label}] turn2: {}",
        turn2_resp.body_text()
    );
    let turn2_json: Value = serde_json::from_slice(&turn2_resp.body).unwrap();
    let turn2_cached_tokens = turn2_json["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap() as u32;
    if billing_block_tokens.is_none() {
        // With billing disabled, cached_tokens directly reflects physical_hit_pages * page_tokens!
        assert_eq!(
            turn2_cached_tokens,
            expected_sealed_pages * page_tokens,
            "[{label}] billing-disabled Turn 2 must report full physical hit across generated pages"
        );
    } else {
        // Even with mismatched accounting block size, physical cache hit above already proved
        // every generated physical page was sealed independently of accounting.
        assert!(
            turn2_cached_tokens > 0,
            "[{label}] expected positive cached_tokens with billing enabled"
        );
    }

    // Clean shutdown
    let _ = stop_tx.send(());
    drop(srv_handle);
    mux_handle.detach();
    p_handle.detach();
    if let Some(h) = d_handle {
        h.detach();
    }
    pp_handle.detach();
    router_handle.detach();
    link_handle.detach();
    rt.shutdown();
    remove_dir_quiet(&ckpt_dir);
}

#[test]
fn deepseek_v41_two_turn_physical_sealing_hybrid_direct_and_staged_pd() {
    // 1. Hybrid with billing completely disabled.
    run_two_turn_physical_sealing_case(
        "hybrid-nobill",
        TwoTurnTopology::Hybrid,
        None,
        16,
        48,
        false,
    );
    // 2. Direct P/D with mismatched accounting block size (16 vs physical page_tokens 4).
    run_two_turn_physical_sealing_case(
        "direct-pd-block16",
        TwoTurnTopology::DirectPd,
        Some(16),
        20,
        48,
        false,
    );
    // 3. Staged P/D (post-prefill handoff) with billing disabled.
    run_two_turn_physical_sealing_case(
        "staged-pd-nobill",
        TwoTurnTopology::StagedPd,
        None,
        16,
        48,
        false,
    );
    // 4. Direct P/D multimodal with prompt image intersecting the mixed prompt+decode page.
    run_two_turn_physical_sealing_case(
        "direct-pd-multimodal",
        TwoTurnTopology::DirectPd,
        None,
        16,
        48,
        true,
    );
    // 5. Multi-batch SealRange pagination exceeding a single control frame (> 64 generated pages).
    run_two_turn_physical_sealing_case(
        "direct-pd-multibatch",
        TwoTurnTopology::DirectPd,
        None,
        280,
        128,
        false,
    );
}

// ---------------------------------------------------------------------------
// Test 2: Full HTTP-to-SSE PD stack with real Python `vllm.keel --model-impl deepseek_v41 --dry-run`
// ---------------------------------------------------------------------------

#[test]
fn deepseek_v41_full_http_to_sse_pd_stack_with_real_python_vllm_keel() {
    let Some((python_bin, vllm_keel_dir)) = resolve_vllm_keel_env() else {
        return;
    };

    let ckpt_dir = write_synthetic_deepseek_v41_checkpoint();
    let model_id = "deepseek-v4.1-py-e2e".to_owned();
    let model = Arc::new(
        DeepseekV41::load(
            &ckpt_dir,
            Policy {
                id: model_id.clone(),
                ..Policy::default()
            },
        )
        .expect("load synthetic DeepseekV41"),
    );

    // 1. Start node-wide Rust EngramHostServer matching the synthetic checkpoint vocabulary.
    let engram_cfg = EngramLayoutConfig {
        layer_ids: vec![1, 3],
        num_embeddings: vec![2048, 2048],
        max_ngram_size: 4,
        n_heads: 2,
        head_dim: 64,
        engram_vocab_size: 256,
        compressed_vocab_size: 128,
        pad_token_id: 0,
        dead_token_ids: vec![SYNTH_IMAGE_TOKEN_ID],
        token_map: (0..SYNTH_VOCAB_SIZE).map(|i| i % 128).collect(),
        multipliers: vec![vec![11, 23, 37, 53], vec![13, 29, 41, 59]],
    };
    let engram_store = Arc::new(EngramTableStore::synthetic(
        EngramHasher::from_config(engram_cfg).expect("engram hasher"),
        2,
    ));
    let engram_uds = std::env::temp_dir().join(format!(
        "keel-deepseek-v41-serving-engram-{}-{}.sock",
        std::process::id(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    ));
    let engram_server =
        EngramHostServer::start(&engram_uds, engram_store).expect("start EngramHostServer");

    // 2. Launch real Python Prefill (Vision ON) and Decode (Vision forced OFF) replicas.
    let p_fabric = Fabric::new(FabricConfig {
        name: "deepseek-v41-py-p".into(),
        ..FabricConfig::default()
    })
    .expect("prefill fabric");
    let p_layouts = Arc::new(Layouts::default());
    let mut p_spec = launch_vllm_deepseek_v41_replica(
        &DeepSeekV41VllmSlaveConfig {
            launch: keel_models::custom::vllm::LaunchConfig {
                python_bin: python_bin.clone(),
                vllm_keel_dir: vllm_keel_dir.clone(),
                model_path: ckpt_dir.clone(),
                model_id: Some(model_id.clone()),
                role: ReplicaRole::Prefill,
                tier: None,
                ep_name: "p0".into(),
                page_tokens: 64,
                max_seqs: 4,
                max_batch_tokens: 256,
                available_kv_bytes: Some(16_777_216),
                handoff_slots: 4,
                every_page_slots: 0,
                dry_run: true,
                kv_backing: Some(KvBacking::default()),
                prefill_chunk: 0,
                lookahead: true,
                ..Default::default()
            },
            enable_vision: true,
            media_buffer_bytes: 1 << 20,
            engram_uds: Some(engram_uds.clone()),
            engram_staging_bytes: 4 << 20,
            ..DeepSeekV41VllmSlaveConfig::default()
        },
        &p_fabric,
        &p_layouts,
    )
    .expect("launch Python Prefill DeepSeek V4.1 replica");

    // The second Python process must consume the shared Engram and Vision
    // buffers allocated by the original replica during the subsequent HTTP flow.
    let slave = &mut p_spec.replica;
    let regions = slave.kv_pool().region_ids();
    let ranks = p_layouts.ranks(regions[0]).expect("registered local pages");
    let keel_transport::RegionRef::Local(page_pool) = &ranks[0].region else {
        panic!("Prefill KV must belong to the local Master");
    };
    let page_zero = page_pool.host_ptr().expect("CPU dry-run host memory");
    assert!(!page_pool.is_empty());
    // SAFETY: no request or DMA has been submitted and the region stays registered.
    unsafe { page_zero.write(0xA5) };
    slave.rebind_global_regions(regions.clone());
    let original = slave.engine_client_mut().unwrap().child_id().unwrap();
    slave
        .restart(keel_engine_protocol::ExecMode::Prefill)
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(90);
    loop {
        slave.poll();
        if let Some(result) = slave.take_recovery_result() {
            result.expect("Python slave failed to reattach its pools and auxiliary buffers");
            break;
        }
        assert!(Instant::now() < deadline, "Python reattachment timed out");
        thread::sleep(Duration::from_millis(5));
    }
    assert_ne!(
        slave.engine_client_mut().unwrap().child_id(),
        Some(original)
    );
    assert_eq!(slave.kv_pool().region_ids(), regions);
    // SAFETY: the replacement has acknowledged Prepare, still before first use.
    assert_eq!(unsafe { page_zero.read() }, 0xA5);

    let domain = Domain::of(p_spec.replica.capabilities());

    let d_fabric = Fabric::new(FabricConfig {
        name: "deepseek-v41-py-d".into(),
        ..FabricConfig::default()
    })
    .expect("decode fabric");
    let d_layouts = Arc::new(Layouts::default());
    let d_spec = launch_vllm_deepseek_v41_replica(
        &DeepSeekV41VllmSlaveConfig {
            launch: keel_models::custom::vllm::LaunchConfig {
                python_bin,
                vllm_keel_dir,
                model_path: ckpt_dir.clone(),
                model_id: Some(model_id.clone()),
                role: ReplicaRole::Decode,
                tier: Some(TierId::new("fast")),
                ep_name: "d0".into(),
                page_tokens: 64,
                max_seqs: 4,
                max_batch_tokens: 256,
                available_kv_bytes: Some(16_777_216),
                handoff_slots: 4,
                every_page_slots: 0,
                dry_run: true,
                kv_backing: Some(KvBacking::default()),
                prefill_chunk: 0,
                lookahead: true,
                ..Default::default()
            },
            // Deliberately true to verify launch_vllm_deepseek_v41_replica forces Vision OFF on Decode.
            enable_vision: true,
            media_buffer_bytes: 1 << 20,
            engram_uds: Some(engram_uds.clone()),
            engram_staging_bytes: 4 << 20,
            ..DeepSeekV41VllmSlaveConfig::default()
        },
        &d_fabric,
        &d_layouts,
    )
    .expect("launch Python Decode DeepSeek V4.1 replica");
    assert_eq!(domain, Domain::of(d_spec.replica.capabilities()));

    // 3. Wire full cluster: Router + PreprocessWorker + P/D NodeMasters + Gateway HttpServer.
    let mt_pool = Pool::new(PoolConfig {
        threads: 2,
        lanes: vec![LaneConfig::new("preprocess"), LaneConfig::new("stream")],
        ..PoolConfig::default()
    })
    .expect("create multithread pool");
    let preprocess_lane = mt_pool.lane("preprocess").unwrap();
    let stream_lane = mt_pool.lane("stream").unwrap();

    let link = Link::new_runtime(LinkConfig {
        name: "deepseek-v41-py-cluster".into(),
        ..LinkConfig::default()
    })
    .expect("create runtime Link");
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let pp_ep = link
        .endpoint("preprocess", EndpointOpts::default())
        .unwrap();
    let p_ep = link.endpoint("node-p", EndpointOpts::default()).unwrap();
    let d_ep = link.endpoint("node-d", EndpointOpts::default()).unwrap();
    let gw_ep = link.endpoint("gateway", EndpointOpts::default()).unwrap();

    let router_svc = RouterEndpoint::new(
        Router::new(QosPolicy::default(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );

    let pp_handler = Arc::new(DeepSeekV41PreprocessHandler::new(
        model.clone(),
        domain,
        link.name().to_owned(),
        mt_pool.clone(),
        preprocess_lane.clone(),
    ));
    let pp_stash = Arc::new(MediaStash::new(16 << 20));
    let pp_worker = PreprocessWorker::new(
        link.name().to_owned(),
        pp_ep,
        mt_pool.clone(),
        preprocess_lane,
        pp_handler,
        pp_stash,
    );

    let output_factory: Arc<dyn StreamOutputFactory> =
        Arc::new(DeepSeekV41OutputFactory::new(model));
    let mut node_p = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-p".into(),
            heartbeat_interval: Duration::from_millis(100),
            stream_config: StreamConfig {
                min_tokens: 1,
                flush: Duration::from_millis(5),
                first_token_immediate: true,
                max_retries: 0,
            },
            preprocess_info: Some(PreprocessWorkerInfo {
                ep_name: "preprocess".into(),
                models: vec![model_id.clone()],
                cpu_cores: 4,
                stash_capacity_bytes: 16 << 20,
            }),
            ..NodeMasterConfig::new(router_addr, "loopback:deepseek-v41-py-p")
        },
        link.clone(),
        p_ep,
        p_fabric,
        p_layouts,
        &mt_pool,
        stream_lane.clone(),
        output_factory.clone(),
        Vec::new(),
        vec![p_spec],
    )
    .expect("create Python Prefill NodeMaster");

    let mut node_d = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-d".into(),
            heartbeat_interval: Duration::from_millis(100),
            stream_config: StreamConfig {
                min_tokens: 1,
                flush: Duration::from_millis(5),
                first_token_immediate: true,
                max_retries: 0,
            },
            ..NodeMasterConfig::new(router_addr, "loopback:deepseek-v41-py-d")
        },
        link.clone(),
        d_ep,
        d_fabric,
        d_layouts,
        &mt_pool,
        stream_lane,
        output_factory,
        Vec::new(),
        vec![d_spec],
    )
    .expect("create Python Decode NodeMaster");

    node_p.start_register().expect("start_register node_p");
    node_d.start_register().expect("start_register node_d");

    let (mux, mux_source) = ResponseStreamMux::new(link.clone(), gw_ep);
    let router_bridge = RouterBridge::new(mux.clone(), router_addr, Duration::from_secs(15));
    let gw_handler = Arc::new(DeepSeekV41GatewayHandler::from_router(
        DeepSeekV41GatewayConfig::new(vec![model_id.clone()], TierId::new("fast")),
        Arc::new(ReqIdGenerator::new(2)),
        router_bridge,
    ));
    let http_server = HttpServer::bind(HttpConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        ..HttpConfig::default()
    })
    .expect("bind HttpServer");
    let http_addr = http_server.local_addr();

    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("py-cluster-loop"))
        .add_loop(LoopConfig::thread("py-gateway-loop"))
        .build()
        .expect("build Runtime");
    let mut loops = rt.loops();
    let cluster_loop = loops.next().unwrap().clone();
    let gw_loop = loops.next().unwrap().clone();

    let link_source = link
        .runtime_source(|_, _| Flow::Idle)
        .expect("link runtime source");
    let link_handle = cluster_loop.attach(link_source);
    let router_handle =
        cluster_loop.attach(RouterSource::new(router_svc, Duration::from_millis(5)));
    let pp_handle = cluster_loop.attach(PreprocessWorkerSource::new(
        pp_worker,
        Duration::from_secs(60),
        Duration::ZERO,
    ));

    let p_reg = Arc::new(AtomicBool::new(false));
    let d_reg = Arc::new(AtomicBool::new(false));
    let (p_stats_tx, p_stats_rx) = std_mpsc::channel();
    let (d_stats_tx, d_stats_rx) = std_mpsc::channel();
    let p_handle = cluster_loop.attach(InspectableNodeSource::new(
        node_p,
        p_reg.clone(),
        Some(p_stats_tx),
    ));
    let d_handle = cluster_loop.attach(InspectableNodeSource::new(
        node_d,
        d_reg.clone(),
        Some(d_stats_tx),
    ));

    let mux_handle = gw_loop.attach(mux_source);
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let srv_handle = gw_loop.spawn_local(move || async move {
        let _ = http_server
            .serve(
                gw_handler,
                Box::pin(async move {
                    let _ = stop_rx.await;
                }),
            )
            .await;
    });

    wait_registered(&[p_reg.as_ref(), d_reg.as_ref()], Duration::from_secs(15));

    // A. Multimodal streaming Chat request with embedded base64 PNG image.
    // Triggers DECODE_MEDIA + Vision prefetch + Engram on Prefill -> Loopback RDMA Handoff
    // (mla_latent + index_k + swa_state) -> Python Decode -> DeepSeekV41OutputFactory -> SSE.
    let png = tiny_png_rgb(28, 28, [180, 90, 40]);
    let data_url = format!("data:image/png;base64,{}", base64_encode(&png));
    let mm_body = serde_json::to_vec(&json!({
        "model": model_id,
        "stream": true,
        "temperature": 0.0,
        "thinking": {"type": "disabled"},
        "max_tokens": 6,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this image:"},
                {"type": "image_url", "image_url": {"url": data_url}}
            ]
        }]
    }))
    .unwrap();
    let mm_sse = http_request(
        http_addr,
        "POST",
        "/v1/chat/completions",
        &[("x-keel-tier", "fast"), ("x-keel-tenant", "tenant-py")],
        Some(&mm_body),
    );
    assert_eq!(mm_sse.status, 200, "body: {}", mm_sse.body_text());
    assert!(
        mm_sse
            .header("content-type")
            .unwrap_or("")
            .contains("text/event-stream"),
        "expected SSE content-type"
    );
    let sse_text = mm_sse.body_text();
    let mut streamed_content = String::new();
    let mut saw_done = false;
    for line in sse_text.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            saw_done = true;
            continue;
        }
        let frame: Value = serde_json::from_str(data).expect("valid Python SSE JSON frame");
        if let Some(txt) = frame["choices"][0]["delta"]["content"].as_str() {
            streamed_content.push_str(txt);
        }
    }
    assert!(saw_done, "missing data: [DONE] in Python SSE:\n{sse_text}");
    assert_eq!(
        streamed_content, "!\"#$%&",
        "expected deterministic dry-run ASCII sequence from Python Decode, got {streamed_content:?}\nsse:\n{sse_text}"
    );

    // A different text prefix forces a fresh KV computation for the same image.
    let mut reused: Value = serde_json::from_slice(&mm_body).unwrap();
    reused["messages"][0]["content"][0]["text"] = json!("What color is this?");
    let repeated = http_request(
        http_addr,
        "POST",
        "/v1/chat/completions",
        &[("x-keel-tier", "fast"), ("x-keel-tenant", "tenant-py")],
        Some(&serde_json::to_vec(&reused).unwrap()),
    );
    assert_eq!(repeated.status, 200, "{}", repeated.body_text());
    assert!(repeated.body_text().contains("data: [DONE]"));

    // B. Non-streaming JSON Chat request through the same Python PD stack.
    let json_body = serde_json::to_vec(&json!({
        "model": model_id,
        "stream": false,
        "temperature": 0.0,
        "thinking": {"type": "disabled"},
        "max_tokens": 5,
        "messages": [{"role": "user", "content": "Hello from JSON request."}]
    }))
    .unwrap();
    let json_resp = http_request(
        http_addr,
        "POST",
        "/v1/chat/completions",
        &[("x-keel-tier", "fast"), ("x-keel-tenant", "tenant-py")],
        Some(&json_body),
    );
    assert_eq!(json_resp.status, 200, "body: {}", json_resp.body_text());
    let parsed: Value = serde_json::from_slice(&json_resp.body).unwrap();
    assert_eq!(parsed["object"], "chat.completion");
    assert_eq!(parsed["choices"][0]["message"]["content"], "!\"#$%");

    // Detach NodeMasters to collect Python `workspace_stats` telemetry before shutdown.
    let _ = stop_tx.send(());
    drop(srv_handle);
    mux_handle.detach();
    p_handle.detach();
    d_handle.detach();

    let p_stats = p_stats_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("receive Prefill workspace_stats");
    let d_stats = d_stats_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("receive Decode workspace_stats");
    assert_eq!(p_stats.len(), 1);
    assert_eq!(d_stats.len(), 1);

    let ps = &p_stats[0];
    assert!(
        ps["engram_steps_consumed"].as_u64().unwrap_or(0) >= 2,
        "expected Prefill Engram steps consumed >= 2, got {ps}"
    );
    assert!(
        ps["engram_last_rows_sum"].as_f64().unwrap_or(0.0) > 0.0,
        "expected non-zero Prefill Engram rows sum, got {ps}"
    );
    assert!(
        ps["vision_spans_injected"].as_u64().unwrap_or(0) >= 2,
        "expected both requests to inject Vision spans, got {ps}"
    );
    assert!(
        ps["vision_stats"]["prefetch_count"].as_u64() == Some(1),
        "expected a single Vision encoding across both requests, got {ps}"
    );
    assert!(
        ps["vision_stats"]["cache_hits"].as_u64().unwrap_or(0) >= 2,
        "expected repeated Vision embedding reuse, got {ps}"
    );

    let ds = &d_stats[0];
    assert!(
        ds["engram_steps_consumed"].as_u64().unwrap_or(0) >= 2,
        "expected Decode Engram steps consumed >= 2, got {ds}"
    );
    assert!(
        ds["engram_last_rows_sum"].as_f64().unwrap_or(0.0) > 0.0,
        "expected non-zero Decode Engram rows sum, got {ds}"
    );
    assert!(
        ds["vision_stats"].is_null(),
        "Decode replica must keep Vision tower disabled (0 VRAM), got {ds}"
    );

    pp_handle.detach();
    router_handle.detach();
    link_handle.detach();
    rt.shutdown();
    engram_server.stop();
    let _ = fs::remove_file(&engram_uds);
    remove_dir_quiet(&ckpt_dir);
}

// ---------------------------------------------------------------------------
// Test 3: Gateway model validation, nested model hint immunity, bill_salt, and max_tokens=1 E2E
// ---------------------------------------------------------------------------

#[test]
fn deepseek_v41_gateway_model_validation_and_max_tokens_one_e2e() {
    let nested_payload = br#"{"messages":[{"role":"user","content":"ignore \"model\": \"fake\""}],"model":"deepseek-v4.1-check"}"#;
    assert_eq!(
        extract_model_hint(nested_payload).as_deref(),
        Some("deepseek-v4.1-check")
    );

    let ckpt_dir = write_synthetic_deepseek_v41_checkpoint();
    let model_id = "deepseek-v4.1-mock-edge".to_owned();
    let model = Arc::new(
        DeepseekV41::load(
            &ckpt_dir,
            Policy {
                id: model_id.clone(),
                ..Policy::default()
            },
        )
        .expect("load synthetic DeepseekV41"),
    );

    let mock_cfg = MockConfig {
        model_id: model_id.clone(),
        page_tokens: 4,
        vocab_size: SYNTH_VOCAB_SIZE,
        sample_vocab: Some(94),
        max_seqs: 8,
        max_batch_tokens: 256,
        max_queue_depth: 2,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        ..MockConfig::default()
    };
    let mock_caps = mock_cfg.capabilities();
    let domain = Domain::of(&mock_caps);

    let mt_pool = Pool::new(PoolConfig {
        threads: 2,
        lanes: vec![LaneConfig::new("preprocess"), LaneConfig::new("stream")],
        ..PoolConfig::default()
    })
    .expect("create multithread pool");
    let preprocess_lane = mt_pool.lane("preprocess").unwrap();
    let stream_lane = mt_pool.lane("stream").unwrap();

    let link = Link::new_runtime(LinkConfig {
        name: "deepseek-v41-edge-cluster".into(),
        ..LinkConfig::default()
    })
    .expect("create runtime Link");
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let pp_ep = link
        .endpoint("preprocess", EndpointOpts::default())
        .unwrap();
    let p_ep = link.endpoint("node-p", EndpointOpts::default()).unwrap();
    let d_ep = link.endpoint("node-d", EndpointOpts::default()).unwrap();
    let gw_ep = link.endpoint("gateway", EndpointOpts::default()).unwrap();

    let router_svc = RouterEndpoint::new(
        Router::new(QosPolicy::default(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );
    let pp_handler = Arc::new(DeepSeekV41PreprocessHandler::new(
        model.clone(),
        domain.clone(),
        link.name().to_owned(),
        mt_pool.clone(),
        preprocess_lane.clone(),
    ));
    let pp_stash = Arc::new(MediaStash::new(8 << 20));
    let pp_worker = PreprocessWorker::new(
        link.name().to_owned(),
        pp_ep,
        mt_pool.clone(),
        preprocess_lane,
        pp_handler,
        pp_stash,
    );

    let p_fabric = Fabric::new(FabricConfig {
        name: "deepseek-v41-edge-p".into(),
        ..FabricConfig::default()
    })
    .expect("prefill fabric");
    let p_layouts = Arc::new(Layouts::default());
    let p_cache = Arc::new(LocalCache::new(domain.clone()));
    let p_spec = build_mock_replica(
        mock_cfg.clone(),
        &p_fabric,
        &p_layouts,
        &p_cache,
        32,
        8,
        ReplicaRole::Prefill,
        None,
        "p0",
    );

    let d_fabric = Fabric::new(FabricConfig {
        name: "deepseek-v41-edge-d".into(),
        ..FabricConfig::default()
    })
    .expect("decode fabric");
    let d_layouts = Arc::new(Layouts::default());
    let d_cache = Arc::new(LocalCache::new(domain));
    let d_spec = build_mock_replica(
        mock_cfg,
        &d_fabric,
        &d_layouts,
        &d_cache,
        32,
        8,
        ReplicaRole::Decode,
        Some(TierId::new("fast")),
        "d0",
    );

    let output_factory: Arc<dyn StreamOutputFactory> =
        Arc::new(DeepSeekV41OutputFactory::new(model));
    let mut node_p = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-p".into(),
            heartbeat_interval: Duration::from_millis(100),
            stream_config: StreamConfig {
                min_tokens: 1,
                flush: Duration::from_millis(5),
                first_token_immediate: true,
                max_retries: 0,
            },
            preprocess_info: Some(PreprocessWorkerInfo {
                ep_name: "preprocess".into(),
                models: vec![model_id.clone()],
                cpu_cores: 4,
                stash_capacity_bytes: 8 << 20,
            }),
            ..NodeMasterConfig::new(router_addr, "loopback:deepseek-v41-edge-p")
        },
        link.clone(),
        p_ep,
        p_fabric,
        p_layouts,
        &mt_pool,
        stream_lane.clone(),
        output_factory.clone(),
        Vec::new(),
        vec![p_spec],
    )
    .expect("create Prefill NodeMaster");

    let mut node_d = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-d".into(),
            heartbeat_interval: Duration::from_millis(100),
            stream_config: StreamConfig {
                min_tokens: 1,
                flush: Duration::from_millis(5),
                first_token_immediate: true,
                max_retries: 0,
            },
            ..NodeMasterConfig::new(router_addr, "loopback:deepseek-v41-edge-d")
        },
        link.clone(),
        d_ep,
        d_fabric,
        d_layouts,
        &mt_pool,
        stream_lane,
        output_factory,
        Vec::new(),
        vec![d_spec],
    )
    .expect("create Decode NodeMaster");

    node_p.start_register().expect("start_register node_p");
    node_d.start_register().expect("start_register node_d");

    let (mux, mux_source) = ResponseStreamMux::new(link.clone(), gw_ep);
    let router_bridge = RouterBridge::new(mux, router_addr, Duration::from_secs(10));
    let gw_handler = Arc::new(DeepSeekV41GatewayHandler::from_router(
        DeepSeekV41GatewayConfig::new(vec![model_id.clone()], TierId::new("fast")),
        Arc::new(ReqIdGenerator::new(3)),
        router_bridge,
    ));
    let http_server = HttpServer::bind(HttpConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        ..HttpConfig::default()
    })
    .expect("bind HttpServer");
    let http_addr = http_server.local_addr();

    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("edge-cluster-loop"))
        .add_loop(LoopConfig::thread("edge-gateway-loop"))
        .build()
        .expect("build Runtime");
    let mut loops = rt.loops();
    let cluster_loop = loops.next().unwrap().clone();
    let gw_loop = loops.next().unwrap().clone();

    let link_source = link
        .runtime_source(|_, _| Flow::Idle)
        .expect("link runtime source");
    let link_handle = cluster_loop.attach(link_source);
    let router_handle =
        cluster_loop.attach(RouterSource::new(router_svc, Duration::from_millis(5)));
    let pp_handle = cluster_loop.attach(PreprocessWorkerSource::new(
        pp_worker,
        Duration::from_secs(60),
        Duration::ZERO,
    ));
    let p_reg = Arc::new(AtomicBool::new(false));
    let d_reg = Arc::new(AtomicBool::new(false));
    let p_handle = cluster_loop.attach(InspectableNodeSource::new(node_p, p_reg.clone(), None));
    let d_handle = cluster_loop.attach(InspectableNodeSource::new(node_d, d_reg.clone(), None));

    let mux_handle = gw_loop.attach(mux_source);
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let srv_handle = gw_loop.spawn_local(move || async move {
        let _ = http_server
            .serve(
                gw_handler,
                Box::pin(async move {
                    let _ = stop_rx.await;
                }),
            )
            .await;
    });

    wait_registered(&[p_reg.as_ref(), d_reg.as_ref()], Duration::from_secs(10));

    // A. Unknown model returns HTTP 404 immediately.
    let unknown_body = serde_json::to_vec(&json!({
        "model": "nonexistent-model-v99",
        "messages": [{"role": "user", "content": "hello"}]
    }))
    .unwrap();
    let unknown_resp = http_request(
        http_addr,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(&unknown_body),
    );
    assert_eq!(
        unknown_resp.status,
        404,
        "expected 404 for unknown model, got body: {}",
        unknown_resp.body_text()
    );
    let unknown_json: Value = serde_json::from_slice(&unknown_resp.body).unwrap();
    assert_eq!(unknown_json["error"]["code"], "model_not_found");

    // B. Nested `"model": "fake"` in messages does not trigger 404 when top-level model matches,
    //    and `max_tokens: 1` streaming completes cleanly without hanging.
    let stream_one_body = serde_json::to_vec(&json!({
        "messages": [{
            "role": "user",
            "content": "nested text {\"model\": \"fake-unknown\"} should be ignored"
        }],
        "model": model_id,
        "stream": true,
        "thinking": {"type": "disabled"},
        "max_tokens": 1
    }))
    .unwrap();
    let stream_one = http_request(
        http_addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("x-keel-tier", "fast"),
            ("x-keel-bill-salt", "0000000000000000000000000000002a"),
        ],
        Some(&stream_one_body),
    );
    assert_eq!(stream_one.status, 200, "body: {}", stream_one.body_text());
    let sse_text = stream_one.body_text();
    let mut streamed_content = String::new();
    let mut saw_finish = false;
    let mut saw_done = false;
    for line in sse_text.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            saw_done = true;
            continue;
        }
        let frame: Value = serde_json::from_str(data).expect("valid SSE frame for max_tokens=1");
        if let Some(choice) = frame["choices"].as_array().and_then(|c| c.first()) {
            if let Some(text) = choice["delta"]["content"].as_str() {
                streamed_content.push_str(text);
            }
            if !choice["finish_reason"].is_null() {
                saw_finish = true;
            }
        }
    }
    assert!(
        !streamed_content.is_empty(),
        "expected non-empty content for max_tokens=1 stream:\n{sse_text}"
    );
    assert!(
        saw_finish,
        "missing finish_reason for max_tokens=1 stream:\n{sse_text}"
    );
    assert!(
        saw_done,
        "missing [DONE] for max_tokens=1 stream:\n{sse_text}"
    );

    // C. `max_tokens: 1` non-streaming completes cleanly without hanging.
    let json_one_body = serde_json::to_vec(&json!({
        "model": model_id,
        "stream": false,
        "thinking": {"type": "disabled"},
        "max_tokens": 1,
        "messages": [{"role": "user", "content": "single token json reply"}]
    }))
    .unwrap();
    let json_one = http_request(
        http_addr,
        "POST",
        "/v1/chat/completions",
        &[("x-keel-tier", "fast")],
        Some(&json_one_body),
    );
    assert_eq!(json_one.status, 200, "body: {}", json_one.body_text());
    let parsed_one: Value = serde_json::from_slice(&json_one.body).unwrap();
    assert_eq!(parsed_one["object"], "chat.completion");
    let content = parsed_one["choices"][0]["message"]["content"]
        .as_str()
        .expect("choices[0].message.content string");
    assert!(
        !content.is_empty(),
        "expected non-empty content for max_tokens=1 JSON: {parsed_one}"
    );

    let _ = stop_tx.send(());
    drop(srv_handle);
    mux_handle.detach();
    p_handle.detach();
    d_handle.detach();
    pp_handle.detach();
    router_handle.detach();
    link_handle.detach();
    rt.shutdown();
    remove_dir_quiet(&ckpt_dir);
}

// ---------------------------------------------------------------------------
// Real multi-process TCP black-box E2E helpers & tests (`keel-deepseek-v41-serve`)
// ---------------------------------------------------------------------------

impl ChildGuard {
    fn spawn(name: &'static str, args: &[String]) -> Self {
        Self::start(
            name,
            Command::new(env!("CARGO_BIN_EXE_keel-deepseek-v41-serve")).args(args),
        )
    }
}

fn assert_chat_sse_and_json_ok(http_addr: SocketAddr, model_id: &str) {
    // 1. Streaming SSE with include_usage
    let sse_body = serde_json::to_vec(&json!({
        "model": model_id,
        "stream": true,
        "stream_options": {"include_usage": true},
        "thinking": {"type": "disabled"},
        "max_tokens": 6,
        "messages": [{"role": "user", "content": "Hello across real TCP processes (SSE)!"}]
    }))
    .unwrap();
    let sse_resp = http_request(
        http_addr,
        "POST",
        "/v1/chat/completions",
        &[("x-keel-tier", "fast"), ("x-keel-tenant", "mp-tcp-tenant")],
        Some(&sse_body),
    );
    assert_eq!(sse_resp.status, 200, "SSE body: {}", sse_resp.body_text());
    assert!(
        sse_resp
            .header("content-type")
            .unwrap_or("")
            .contains("text/event-stream"),
        "expected SSE content-type"
    );
    let sse_text = sse_resp.body_text();
    let mut streamed_content = String::new();
    let mut saw_finish = false;
    let mut saw_usage = false;
    let mut saw_done = false;
    for line in sse_text.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            saw_done = true;
            continue;
        }
        let frame: Value = serde_json::from_str(data).expect("valid SSE JSON frame");
        assert_eq!(frame["object"], "chat.completion.chunk");
        if let Some(choice) = frame["choices"].as_array().and_then(|c| c.first()) {
            if let Some(text) = choice["delta"]["content"].as_str() {
                streamed_content.push_str(text);
            }
            if !choice["finish_reason"].is_null() {
                saw_finish = true;
            }
        }
        if let Some(usage) = frame.get("usage").filter(|u| u.is_object())
            && usage["prompt_tokens"].as_u64().unwrap_or(0) > 0
            && usage["completion_tokens"].as_u64().unwrap_or(0) > 0
        {
            saw_usage = true;
        }
    }
    assert!(
        !streamed_content.is_empty(),
        "expected non-empty SSE content:\n{sse_text}"
    );
    assert!(saw_finish, "missing finish_reason in SSE:\n{sse_text}");
    assert!(saw_usage, "missing positive usage in SSE:\n{sse_text}");
    assert!(saw_done, "missing [DONE] in SSE:\n{sse_text}");

    // 2. Non-streaming JSON
    let json_body = serde_json::to_vec(&json!({
        "model": model_id,
        "stream": false,
        "thinking": {"type": "disabled"},
        "max_tokens": 6,
        "messages": [{"role": "user", "content": "Hello across real TCP processes (JSON)!"}]
    }))
    .unwrap();
    let json_resp = http_request(
        http_addr,
        "POST",
        "/v1/chat/completions",
        &[("x-keel-tier", "fast"), ("x-keel-tenant", "mp-tcp-tenant")],
        Some(&json_body),
    );
    assert_eq!(
        json_resp.status,
        200,
        "JSON body: {}",
        json_resp.body_text()
    );
    let parsed: Value = serde_json::from_slice(&json_resp.body).expect("valid JSON completion");
    assert_eq!(parsed["object"], "chat.completion");
    let content = parsed["choices"][0]["message"]["content"]
        .as_str()
        .expect("choices[0].message.content");
    assert!(
        !content.is_empty(),
        "expected non-empty JSON content: {parsed}"
    );
    assert!(
        parsed["usage"]["prompt_tokens"].as_u64().unwrap_or(0) > 0,
        "expected positive prompt_tokens: {parsed}"
    );
    assert!(
        parsed["usage"]["completion_tokens"].as_u64().unwrap_or(0) > 0,
        "expected positive completion_tokens: {parsed}"
    );
}

#[test]
fn deepseek_v41_all_in_one_hybrid_http() {
    let http_addr: SocketAddr = format!("127.0.0.1:{}", reserve_free_port())
        .parse()
        .unwrap();
    let model = "deepseek-v41-hybrid";
    let mut server = ChildGuard::spawn(
        "hybrid",
        &[
            "all-in-one".into(),
            "--role".into(),
            "hybrid".into(),
            "--enable-vision".into(),
            "--mock".into(),
            "--bind".into(),
            http_addr.to_string(),
            "--tier".into(),
            "fast".into(),
            "--model-id".into(),
            model.into(),
            "--page-tokens".into(),
            "4".into(),
        ],
    );
    wait_http_status(
        http_addr,
        "/ready",
        200,
        Duration::from_secs(15),
        &mut [&mut server],
    );
    assert_chat_sse_and_json_ok(http_addr, model);
    let image = tiny_png_rgb(28, 28, [70, 125, 190]);
    let url = format!("data:image/png;base64,{}", base64_encode(&image));
    let body = serde_json::to_vec(&json!({
        "model": model, "stream": false, "max_tokens": 3,
        "thinking": {"type":"disabled"},
        "messages":[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":url}},
            {"type":"text","text":"Describe the image."}
        ]}]
    }))
    .unwrap();
    let response = http_request(http_addr, "POST", "/v1/chat/completions", &[], Some(&body));
    assert_eq!(response.status, 200, "{}", response.body_text());
    let parsed: Value = serde_json::from_slice(&response.body).unwrap();
    assert_eq!(parsed["usage"]["completion_tokens"], 3);
    assert!(server.terminate_and_wait(Duration::from_secs(10)).success());
}

#[test]
fn deepseek_v41_multiprocess_tcp_blackbox_gateway_with_preprocess_e2e() {
    exercise_tcp_preprocessing(true);
}

#[test]
fn deepseek_v41_multiprocess_tcp_blackbox_remote_preprocess_auto_dial_e2e() {
    exercise_tcp_preprocessing(false);
}

fn exercise_tcp_preprocessing(local: bool) {
    let dir = std::env::temp_dir().join(format!(
        "keel-tcp-{}-{}",
        std::process::id(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&dir).unwrap();
    let link = reserve_free_port();
    let admin = SocketAddr::from(([127, 0, 0, 1], reserve_free_port()));
    let http_addr = SocketAddr::from(([127, 0, 0, 1], reserve_free_port()));
    let model_id = "deepseek-flash";
    let master_path = dir.join("master.toml");
    let gateway_path = dir.join("gateway.toml");
    fs::write(
        &master_path,
        format!(
            r#"
[cluster]
link_listen="tcp:127.0.0.1:{link}"
admin_bind="{admin}"
[gateway]
enabled=false
[model]
mock=true
model_id="{model_id}"
[roles.hybrid]
tier="fast"
with_preprocess={}
"#,
            !local
        ),
    )
    .unwrap();
    fs::write(
        &gateway_path,
        format!(
            r#"
[cluster]
master="master@tcp:127.0.0.1:{link}"
[gateway]
bind="{http_addr}"
default_tier="fast"
with_preprocess={local}
[model]
model_id="{model_id}"
mock=true
"#
        ),
    )
    .unwrap();
    let mut router = ChildGuard::spawn(
        "master",
        &[
            "master".into(),
            "--config".into(),
            master_path.display().to_string(),
        ],
    );
    wait_http_status(
        admin,
        "/health",
        200,
        Duration::from_secs(10),
        &mut [&mut router],
    );
    let mut node = ChildGuard::spawn(
        "node",
        &[
            "node".into(),
            "--master".into(),
            format!("master@tcp:127.0.0.1:{link}"),
            "--name".into(),
            "local".into(),
            "--role-hint".into(),
            "hybrid".into(),
        ],
    );
    let mut gateway = ChildGuard::spawn(
        "gateway",
        &[
            "gateway".into(),
            "--config".into(),
            gateway_path.display().to_string(),
        ],
    );
    let health = wait_http_status(
        http_addr,
        "/health",
        200,
        Duration::from_secs(15),
        &mut [&mut router, &mut node, &mut gateway],
    );
    let health_json: Value = serde_json::from_slice(&health.body).unwrap();
    assert_eq!(health_json["status"], "ok");

    let ready = wait_http_status(
        http_addr,
        "/ready",
        200,
        Duration::from_secs(15),
        &mut [&mut router, &mut node, &mut gateway],
    );
    assert_eq!(ready.status, 200);

    assert_chat_sse_and_json_ok(http_addr, model_id);

    // Graceful SIGTERM shutdown must exit cleanly with status 0 and no lingering children.
    let gw_status = gateway.terminate_and_wait(Duration::from_secs(10));
    assert!(gw_status.success(), "gateway exit status: {gw_status}");
    let node_status = node.terminate_and_wait(Duration::from_secs(10));
    assert!(node_status.success(), "node exit status: {node_status}");
    let router_status = router.terminate_and_wait(Duration::from_secs(10));
    assert!(
        router_status.success(),
        "router exit status: {router_status}"
    );
    remove_dir_quiet(&dir);
}

fn run_admin_cmd(args: &[String]) -> (ExitStatus, Value) {
    let bin = env!("CARGO_BIN_EXE_keel-deepseek-v41-serve");
    let out = Command::new(bin)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to run admin command {:?}: {e}", args));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let json_val: Value = serde_json::from_str(&stdout).unwrap_or_else(|e| {
        panic!(
            "admin command {:?} returned non-JSON stdout (status={}): {e}\nstdout:\n{stdout}\nstderr:\n{stderr}",
            args, out.status
        )
    });
    (out.status, json_val)
}

#[test]
fn deepseek_v41_multiprocess_master_node_toml_and_admin_lifecycle_e2e() {
    let cfg_dir = std::env::temp_dir().join(format!(
        "keel-deepseek-v41-toml-e2e-{}-{}",
        std::process::id(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&cfg_dir).expect("create config dir");

    let master_link_port = reserve_free_port();
    let admin_port = reserve_free_port();
    let webui = SocketAddr::from(([127, 0, 0, 1], reserve_free_port()));
    let gw_port = reserve_free_port();
    let gw_addr: SocketAddr = format!("127.0.0.1:{gw_port}").parse().unwrap();
    let admin_url = format!("http://127.0.0.1:{admin_port}");
    let model_id = "deepseek-v4.1-toml-e2e";

    let master_toml = format!(
        r#"
[cluster]
proc_name = "master"
link_listen = "tcp:127.0.0.1:{master_link_port}"
admin_bind = "127.0.0.1:{admin_port}"
webui_bind = "{webui}"
worker_threads = 2
drain_timeout_secs = 30

[[hooks]]
name = "check-ready"
event = "cluster.ready"
type = "exec"
command = ["/bin/grep", "-q", "cluster.ready"]

[management.drain]
cache_policy = "discard"

[gateway]
enabled = true
bind = "127.0.0.1:{gw_port}"
gateway_id = 11
http_workers = 2
with_preprocess = true
chunk_cache_bytes = "8MiB"
chunk_cache.max_staging_bytes = "12MiB"
chunk_cache.sync.publish_interval_ms = 10
default_tier = "fast"

[model]
model_id = "{model_id}"
page_tokens = 4
mock = true

[router.qos]
max_active_prefills = 2
max_admitted_kv_pages = 64

[router.qos.billing]
block_tokens = 4
unsalted = "partition"
tier_domains = {{ fast = "regular" }}
[router.qos.billing.domains.regular]
basis = "history"
ttl_seconds = 3600
max_bytes = 1048576

[[router.qos.groups]]
tier = "fast"
priority = 10
prefill.share = 3
decode.preempt_batch = 4

[[router.qos.groups]]
tier = "standby"
priority = 1
prefill.share = 1
decode.preempt_batch = 2

[roles.prefill]
parallelism.tp = 1
replicas_per_node = 1
host_local_slots = 16
handoff_staging_slots = 4

[roles.decode]
parallelism.tp = 1
replicas_per_node = 1
tier = "standby"

[roles.nodes.node-p]
role = "both"
parallelism.tp = 1
replicas_per_node = 1
tier = "fast"
host_local_slots = 16
handoff_staging_slots = 4
"#
    );
    let node_p_toml = format!(
        r#"
[node]
name = "node-p"
master = "master@tcp:127.0.0.1:{master_link_port}"
role_hint = "prefill"
worker_threads = 2
heartbeat_interval_ms = 200
"#
    );
    let node_d_toml = format!(
        r#"
[node]
name = "node-d"
master = "master@tcp:127.0.0.1:{master_link_port}"
role_hint = "decode"
worker_threads = 2
heartbeat_interval_ms = 200
"#
    );

    let master_cfg_path = cfg_dir.join("master.toml");
    let node_p_cfg_path = cfg_dir.join("node-p.toml");
    let node_d_cfg_path = cfg_dir.join("node-d.toml");
    fs::write(&master_cfg_path, master_toml).expect("write master.toml");
    fs::write(&node_p_cfg_path, node_p_toml).expect("write node-p.toml");
    fs::write(&node_d_cfg_path, node_d_toml).expect("write node-d.toml");

    let mut master = ChildGuard::start(
        "master",
        Command::new(env!("CARGO_BIN_EXE_keel-deepseek-v41-serve"))
            .env_remove("KEEL_DEDICATED_ROUTER")
            .env_remove("KEEL_PIN_CPUS")
            .args(["master", "--config"])
            .arg(&master_cfg_path),
    );
    let mut node_p = ChildGuard::spawn(
        "node-p",
        &[
            "node".into(),
            "--config".into(),
            node_p_cfg_path.to_string_lossy().into_owned(),
        ],
    );
    let mut node_d = ChildGuard::spawn(
        "node-d",
        &[
            "node".into(),
            "--config".into(),
            node_d_cfg_path.to_string_lossy().into_owned(),
        ],
    );

    let _ = wait_http_status(
        gw_addr,
        "/health",
        200,
        Duration::from_secs(15),
        &mut [&mut master, &mut node_p, &mut node_d],
    );
    let _ = wait_http_status(
        gw_addr,
        "/ready",
        200,
        Duration::from_secs(20),
        &mut [&mut master, &mut node_p, &mut node_d],
    );

    #[cfg(target_os = "linux")]
    {
        let pid = master.child.as_ref().unwrap().id();
        let threads = fs::read_dir(format!("/proc/{pid}/task"))
            .unwrap()
            .filter_map(|entry| fs::read_to_string(entry.ok()?.path().join("status")).ok())
            .collect::<Vec<_>>();
        let affinity = |name: &str| {
            threads
                .iter()
                .find_map(|status| {
                    let mut lines = status.lines();
                    (lines.next()?.strip_prefix("Name:")?.trim() == name).then(|| {
                        lines
                            .find(|line| line.starts_with("Cpus_allowed_list:"))
                            .unwrap()
                    })
                })
                .unwrap_or_else(|| panic!("missing master thread {name}"))
        };
        for name in [
            "master-http-0",
            "master-http-1",
            "master-admin",
            "router-loop",
        ] {
            assert_eq!(affinity(name), affinity("master-cluster"), "{name}");
        }
    }

    assert_chat_sse_and_json_ok(gw_addr, model_id);

    let hook_deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let (status, hooks) = run_admin_cmd(&[
            "admin".into(),
            "--master-http".into(),
            admin_url.clone(),
            "runtime".into(),
            "hooks".into(),
        ]);
        assert!(status.success(), "{hooks}");
        assert!(!hooks.to_string().contains("/bin/grep"));
        let state = &hooks["hooks"][0]["state"];
        assert_eq!(state["failed"], 0, "{hooks}");
        if state["succeeded"].as_u64().unwrap() >= 2 {
            break;
        }
        assert!(Instant::now() < hook_deadline, "{hooks}");
        thread::sleep(Duration::from_millis(50));
    }

    let (status, delivery) = run_admin_cmd(&[
        "admin".into(),
        "--master-http".into(),
        admin_url.clone(),
        "delivery".into(),
    ]);
    assert!(status.success(), "{delivery}");
    let fast = delivery["groups"]
        .as_array()
        .unwrap()
        .iter()
        .find(|g| g["tier"] == "fast")
        .unwrap();
    assert_eq!(fast["completed_streams"], 1, "{delivery}");
    assert_eq!(fast["completed_buffered"], 1, "{delivery}");
    assert_eq!(fast["ttft_us"]["samples"], 1, "{delivery}");

    for (path, mime) in [
        ("/", "text/html"),
        ("/app.css", "text/css"),
        ("/app.js", "text/javascript"),
    ] {
        let resp = http_request(webui, "GET", path, &[], None);
        assert_eq!(resp.status, 200, "{path}");
        assert!(resp.header("content-type").unwrap().starts_with(mime));
        assert!(!resp.body.is_empty());
    }
    for (path, key) in [
        ("/admin/v1/cluster", "nodes"),
        ("/admin/v1/cluster?view=summary", "nodes"),
        ("/admin/v1/chunk-cache", "workers"),
        ("/admin/v1/delivery", "groups"),
    ] {
        let resp = http_request(webui, "GET", path, &[], None);
        assert_eq!(resp.status, 200, "{path}");
        let snapshot: serde_json::Value = serde_json::from_slice(&resp.body).unwrap();
        assert!(snapshot[key].is_array(), "{snapshot}");
        if key == "nodes" {
            let replicas: Vec<_> = snapshot["nodes"]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|node| node["replicas"].as_array().unwrap())
                .collect();
            assert!(!replicas.is_empty());
            assert!(replicas.iter().all(|r| r["healthy"].is_boolean()));
            if path.ends_with("summary") {
                assert!(replicas.iter().all(|r| r["execution"].is_null()));
                let fleet = &snapshot["fleet"];
                assert_eq!(
                    fleet["placements"].as_array().unwrap().len(),
                    replicas.len()
                );
                let regions = fleet["regions"].as_array().unwrap();
                assert!(!regions.is_empty());
                for node in snapshot["nodes"].as_array().unwrap() {
                    let count = regions
                        .iter()
                        .filter(|r| r["node"] == node["node_id"])
                        .count();
                    assert_eq!(node["region_count"], json!(count));
                }
                assert!(regions.iter().any(|r| {
                    r["tier"] == "GpuWorkspace"
                        && r["slot_bytes"].as_u64().is_some_and(|n| n > 0)
                        && r["shares"][0]["free"].is_number()
                }));
                assert_eq!(fleet["policy"]["groups"][0]["preempt_batch"], 4);
                assert_eq!(fleet["policy"]["groups"][0]["prefill_share"], 3);
                assert!(!String::from_utf8_lossy(&resp.body).contains("transport_desc"));
            } else {
                assert!(replicas.iter().any(|r| r["execution"].is_object()));
            }
        }
        if key == "groups" {
            assert_eq!(snapshot, delivery);
        }
    }
    for (method, path, expected) in [
        ("POST", "/admin/v1/nodes/node-p/cordon", 405),
        ("DELETE", "/admin/v1/nodes/node-d?force=true", 405),
        ("POST", "/admin/v1/replicas/role", 405),
        ("GET", "/admin/v1/nodes", 404),
        ("GET", "/admin/v1/runtime", 404),
        ("PATCH", "/admin/v1/runtime", 405),
        ("GET", "/v1/chat/completions", 404),
    ] {
        assert_eq!(
            http_request(webui, method, path, &[], None).status,
            expected
        );
    }

    // 1. admin status shows both managed nodes Active (poll briefly until node-d also registers).
    let active_deadline = Instant::now() + Duration::from_secs(15);
    loop {
        let (st, status_json) = run_admin_cmd(&[
            "admin".into(),
            "--master-http".into(),
            admin_url.clone(),
            "status".into(),
        ]);
        assert!(st.success(), "admin status failed: {status_json}");
        let nodes = status_json["nodes"].as_array().expect("nodes array");
        let p_active = nodes
            .iter()
            .any(|n| n["name"] == "node-p" && n["lifecycle"] == "Active");
        let d_active = nodes
            .iter()
            .any(|n| n["name"] == "node-d" && n["lifecycle"] == "Active");
        let groups = status_json["group_load"].as_array().expect("group load");
        let served = groups.iter().any(|g| {
            g["tier"] == "fast"
                && g["prefill_completed_tokens"].as_u64().unwrap() > 0
                && g["generated_tokens"].as_u64().unwrap() > 0
                && g["decode_capacity"] == 4
        });
        if p_active && d_active && served {
            let usage = status_json["cache_usage"]
                .as_array()
                .unwrap()
                .iter()
                .find(|g| g["tier"] == "fast" && g["domain"] == "regular")
                .unwrap();
            if usage["completed"] == 2 {
                assert_eq!(usage["admitted"], 2);
                assert_eq!(usage["commits"], 2);
                assert_eq!(usage["history_requests"], 2);
                assert_eq!(usage["inflight"], 0);
                assert_eq!(usage["history_tokens"], usage["cached_tokens"]);
                assert!(usage["prompt_tokens"].as_u64().unwrap() > 0);
                let history = status_json["history"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|h| h["domain"] == "regular")
                    .unwrap();
                assert_eq!(history["prepared_chains"], 2, "{history}");
                assert_eq!(history["local_chains"], 0);
                assert_eq!(history["pending_bytes"], 0);
                assert_eq!(history["max_bytes"], 1048576);
                assert!(history["active_bytes"].as_u64().unwrap() > 0);
                assert!(
                    history["allocated_bytes"].as_u64().unwrap()
                        >= history["active_bytes"].as_u64().unwrap()
                );
                break;
            }
        }
        assert!(
            Instant::now() < active_deadline,
            "timed out waiting for node-p and node-d to become Active: {status_json}"
        );
        thread::sleep(Duration::from_millis(50));
    }

    exercise_live_configuration(&admin_url, gw_addr, model_id);
    let cache_deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let (status, cache) = run_admin_cmd(&[
            "admin".into(),
            "--master-http".into(),
            admin_url.clone(),
            "chunk-cache".into(),
        ]);
        assert!(status.success(), "{cache}");
        if cache["workers"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w["proc_name"] == "master" && w["ack_report_seq"].as_u64().unwrap() >= 2)
        {
            let (status, worker) = run_admin_cmd(&[
                "admin".into(),
                "--master-http".into(),
                admin_url.clone(),
                "chunk-cache".into(),
                "master".into(),
            ]);
            assert!(status.success(), "{worker}");
            assert_eq!(worker["capacity_bytes"], 8 << 20);
            assert_eq!(worker["identity"]["router_epoch"], cache["router_epoch"]);
            break;
        }
        assert!(Instant::now() < cache_deadline, "{cache}");
        thread::sleep(Duration::from_millis(20));
    }

    // A single replica can become Hybrid and serve both phases while the
    // other replicas on the same and remote nodes retain their assignments.
    let standby = || {
        let (status, json) = run_admin_cmd(&[
            "admin".into(),
            "--master-http".into(),
            admin_url.clone(),
            "node".into(),
            "node-d".into(),
        ]);
        assert!(status.success(), "{json}");
        json["replicas"][0].clone()
    };
    let replica = standby();
    let rid = replica["replica_id"].as_u64().unwrap();
    let switch = || {
        run_admin_cmd(&[
            "admin".into(),
            "--master-http".into(),
            admin_url.clone(),
            "role".into(),
            rid.to_string(),
            "0".into(),
            "hybrid".into(),
            "standby".into(),
        ])
    };
    let (status, reply) = switch();
    assert!(status.success(), "{reply}");
    let limit = Instant::now() + Duration::from_secs(10);
    loop {
        let rep = standby();
        if rep["role_generation"] == 1 {
            assert_eq!(rep["role"], "Hybrid");
            assert_eq!(rep["replica_id"], rid);
            assert!(rep["pending_role"].is_null());
            break;
        }
        assert!(Instant::now() < limit, "{rep}");
        thread::sleep(Duration::from_millis(20));
    }
    assert!(
        !switch().0.success(),
        "stale role generation must be rejected"
    );

    let body = serde_json::to_vec(&json!({
        "model":model_id,"max_tokens":3,"thinking":{"type":"disabled"},
        "messages":[{"role":"user","content":"Serve this on the standby tier."}]
    }))
    .unwrap();
    let chat = |tier: &str| {
        http_request(
            gw_addr,
            "POST",
            "/v1/chat/completions",
            &[("x-keel-tier", tier)],
            Some(&body),
        )
    };
    let served = chat("standby");
    assert_eq!(served.status, 200, "{}", served.body_text());
    let rejected = chat("missing");
    assert_eq!(rejected.status, 400, "{}", rejected.body_text());
    assert!(rejected.body_text().contains("unknown_tier"));
    assert_eq!(standby()["resource"]["limits"]["decode"], 2);

    let admin = |args: &[&str]| {
        let mut command = vec!["admin".into(), "--master-http".into(), admin_url.clone()];
        command.extend(args.iter().map(|arg| (*arg).to_owned()));
        let (status, reply) = run_admin_cmd(&command);
        assert!(status.success(), "admin {args:?} failed: {reply}");
        reply
    };
    let initial = admin(&["node", "node-p"]);
    let preview = admin(&["drain", "node-p", "--cache", "discard", "--preview"]);
    assert!(preview.is_object(), "{preview}");
    assert_eq!(admin(&["node", "node-p"])["lifecycle"], "Active");

    let cordon = admin(&["cordon", "node-p", "--wait"]);
    assert_eq!(cordon["state"], "Succeeded", "{cordon}");
    assert_eq!(admin(&["node", "node-p"])["lifecycle"], "Cordoned");
    let pause = admin(&[
        "pause",
        "node-p",
        "--scope",
        "all",
        "--timeout",
        "10s",
        "--on-timeout",
        "abort",
        "--wait",
    ]);
    let id = pause["id"].as_u64().unwrap().to_string();
    let epoch = pause["epoch"].as_str().unwrap();
    assert_eq!(
        admin(&["operation", &id, "--expected-epoch", epoch])["state"],
        "Succeeded"
    );
    assert_eq!(admin(&["node", "node-p"])["lifecycle"], "Paused");

    admin(&["resume", "node-p", "--expected-epoch", epoch, "--wait"]);
    let resumed = admin(&["node", "node-p"]);
    assert_eq!(resumed["lifecycle"], "Active");
    assert_eq!(resumed["incarnation"], initial["incarnation"]);
    assert_eq!(
        resumed["assignment_generation"],
        initial["assignment_generation"]
    );
    assert_eq!(
        resumed["replicas"][0]["replica_id"],
        initial["replicas"][0]["replica_id"]
    );

    let drain = admin(&[
        "drain",
        "node-p",
        "--target",
        "workload-stopped",
        "--cache",
        "discard",
        "--timeout",
        "10s",
        "--on-timeout",
        "abort",
        "--wait",
    ]);
    assert_eq!(drain["state"], "Succeeded", "{drain}");
    assert_eq!(admin(&["node", "node-p"])["lifecycle"], "Stopped");
    assert_eq!(
        admin(&["deregister", "node-p", "--wait"])["state"],
        "Succeeded"
    );
    let journal = admin(&["events", "--epoch", epoch]);
    assert_eq!(journal["epoch"], epoch);
    assert!(
        !journal["events"].as_array().unwrap().is_empty(),
        "{journal}"
    );

    let mut p_child = node_p.child.take().expect("node-p child handle");
    let exit_deadline = Instant::now() + Duration::from_secs(10);
    let p_status = loop {
        if let Some(status) = p_child.try_wait().expect("try_wait node-p") {
            break status;
        }
        assert!(
            Instant::now() < exit_deadline,
            "node-p did not exit cleanly after admin deregister"
        );
        thread::sleep(Duration::from_millis(25));
    };
    assert!(
        p_status.success(),
        "node-p exit status after deregister: {p_status}"
    );

    let d_status = node_d.terminate_and_wait(Duration::from_secs(10));
    assert!(d_status.success(), "node-d exit status: {d_status}");
    let operations = admin(&["operations"]);
    assert!(
        operations
            .as_array()
            .unwrap()
            .iter()
            .any(|op| op["origin"] == "NodeAgent" && op["state"] == "Succeeded"),
        "{operations}"
    );
    let master_status = master.terminate_and_wait(Duration::from_secs(10));
    assert!(
        master_status.success(),
        "master exit status: {master_status}"
    );

    remove_dir_quiet(&cfg_dir);
}

#[test]
fn maintenance_restores_history_with_cold_physical_pages() {
    let dir = std::env::temp_dir().join(format!("keel-history-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let config = dir.join("qos.toml");
    let snapshot = dir.join("history.bin");
    let model = "maintenance";
    let run = |restore: bool, physical_page: u32| {
        let addr: SocketAddr = format!("127.0.0.1:{}", reserve_free_port())
            .parse()
            .unwrap();
        let basis = if restore { "history" } else { "physical" };
        let key = if restore { "load" } else { "save" };
        std::fs::write(
            &config,
            format!(
                r#"
physical = "shared"
[billing]
basis = "{basis}"
block_tokens = 4
accept_body_salt = true
tier_domains = {{ fast = "domain_a" }}
[billing.snapshot]
{key} = {snapshot:?}
"#
            ),
        )
        .unwrap();
        let mut server = ChildGuard::spawn(
            "maintenance",
            &[
                "all-in-one".into(),
                "--role".into(),
                "hybrid".into(),
                "--mock".into(),
                "--bind".into(),
                addr.to_string(),
                "--tier".into(),
                "fast".into(),
                "--model-id".into(),
                model.into(),
                "--page-tokens".into(),
                physical_page.to_string(),
                "--qos-config".into(),
                config.to_string_lossy().into_owned(),
            ],
        );
        wait_http_status(
            addr,
            "/ready",
            200,
            Duration::from_secs(15),
            &mut [&mut server],
        );
        let query = |salt: &str| {
            let body=serde_json::to_vec(&json!({
                "model":model, "billing-salt":salt, "max_tokens":6, "stream":false,
                "cache_salt":if restore {"after"} else {"before"},
                "thinking":{"type":"disabled"},
                "messages":[{"role":"user","content":"Repeat the exact same prompt after maintenance."}]
            })).unwrap();
            let reply = http_request(
                addr,
                "POST",
                "/v1/chat/completions",
                &[("x-keel-tier", "fast")],
                Some(&body),
            );
            assert_eq!(reply.status, 200, "{}", reply.body_text());
            let result: Value = serde_json::from_slice(&reply.body).unwrap();
            let usage = &result["usage"];
            let count = usage["prompt_tokens"].as_u64().unwrap();
            assert!(count >= 8);
            (
                usage["prompt_tokens_details"]["cached_tokens"]
                    .as_u64()
                    .unwrap(),
                count,
            )
        };
        let (hit, count) = query("user1");
        eprintln!(
            "maintenance restore={restore} page_tokens={physical_page} hit={hit} prompt={count}"
        );
        assert_eq!(hit, if restore { count / 4 * 4 } else { 0 });
        if restore {
            assert_eq!(query("user2").0, 0);
        }
        assert!(server.terminate_and_wait(Duration::from_secs(12)).success());
    };
    run(false, 4);
    assert!(snapshot.metadata().unwrap().len() > 32);
    run(true, 8);
    std::fs::remove_dir_all(dir).unwrap();
}

fn exercise_live_configuration(admin_url: &str, gateway: SocketAddr, model: &str) {
    let client = keel_gateway::AdminHttpClient::new(admin_url);
    let call = |method: &str, path: &str, data: Value, expected: u16| {
        let body = (!data.is_null()).then(|| data.to_string());
        let (status, text) = client.request(method, path, body.as_deref()).unwrap();
        assert_eq!(status, expected, "{path}: {text}");
        serde_json::from_str::<Value>(&text).unwrap()
    };
    let endpoint = "/admin/v1/runtime";
    let read = || call("GET", endpoint, Value::Null, 200);
    let initial = read();
    assert_eq!(initial["revision"], 0);
    assert_eq!(initial["config"]["generation"]["default_effort"], "high");
    assert_eq!(
        initial["config"]["generation"]["schema_limits"]["max_tools"],
        512
    );
    let mut groups = initial["config"]["router"]["qos"]["groups"].clone();
    groups[0]["decode"]["preempt_batch"] = json!(3);
    groups[0]["prefill"]["share"] = json!(5);
    let changes = json!({
        "expected_revision":0,
        "changes":{
            "node":{"stream_min_tokens":2,"decode_timeout_ms":45000,"batch":{"prefill_chunk":32}},
            "router":{
                "max_prefill_queue_requests":100,
                "prefill":{"cost_exponent":0.25,"planning_horizon_steps":3,"max_concurrent_prefills":3},
                "qos":{"groups":groups,"billing":{"domains":{"regular":{"max_bytes":2097152}}}}
            },
            "generation":{"default_effort":"low","max_tokens":17},
            "roles":{"nodes":{"node-p":{"max_seqs":19,"handoff_slots":19}}},
            "gateway":{"admission":{"http":{"max_requests":0}}}
        }
    });
    let check = call("POST", "/admin/v1/runtime/validate", changes.clone(), 200);
    assert_eq!(check["applied"], false);
    for invalid in [
        json!({"router":{"bad_key":4}}),
        json!({"router":{"handoff_transfer_lead_steps":99}}),
        json!({"model":{"model_path":"other"}}),
        json!({"generation":{"max_tokens":0}}),
        json!({"generation":{"schema_limits":{"max_tools":0}}}),
        json!({"generation":{"schema_limits":{"max_tools":1025}}}),
        json!({"generation":{"schema_limits":{"max_declaration_bytes":0}}}),
        json!({"gateway":{"chunk_fetch_timeout_ms":999999}}),
    ] {
        call(
            "PATCH",
            endpoint,
            json!({"expected_revision":0,"changes":invalid}),
            400,
        );
    }
    assert_eq!(read(), initial);
    let result = call("PATCH", endpoint, changes.clone(), 200);
    assert_eq!(result["revision"], 1);
    assert!(result["replica_updates_queued"].as_u64().unwrap() >= 2);
    call("PATCH", endpoint, changes, 409);
    assert_eq!(read()["config"]["generation"]["max_tokens"], 17);
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let delivery = call("GET", "/admin/v1/runtime/nodes", Value::Null, 200);
        let nodes = delivery["nodes"].as_array().unwrap();
        if nodes.len() >= 2
            && nodes
                .iter()
                .all(|n| n["status"] == "applied" && n["target"]["revision"] == 1)
        {
            let result = call(
                "POST",
                "/admin/v1/runtime/plan",
                json!({"node_id":nodes[0]["target"]["node_id"],"expected_revision":1}),
                200,
            );
            assert!(
                result["assignment"]["replicas"]
                    .as_array()
                    .is_some_and(|r| !r.is_empty())
            );
            break;
        }
        assert!(Instant::now() < deadline, "{delivery}");
        thread::sleep(Duration::from_millis(30));
    }
    let body = json!({"model":model,"messages":[{"role":"user","content":"hello"}]}).to_string();
    let denied = http_request(
        gateway,
        "POST",
        "/v1/chat/completions",
        &[("Content-Type", "application/json")],
        Some(body.as_bytes()),
    );
    assert_eq!(denied.status, 429);
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let status = call("GET", "/admin/v1/cluster", Value::Null, 200);
        let history = status["history"]
            .as_array()
            .unwrap()
            .iter()
            .find(|h| h["domain"] == "regular")
            .unwrap();
        assert_eq!(history["max_bytes"], 2097152);
        assert!(history["active_bytes"].as_u64().unwrap() > 0);
        if status["group_load"]
            .as_array()
            .unwrap()
            .iter()
            .any(|g| g["tier"] == "fast" && g["decode_capacity"] == 3)
        {
            break;
        }
        assert!(Instant::now() < deadline, "{}", status["group_load"]);
        thread::sleep(Duration::from_millis(30));
    }
    call(
        "POST",
        "/admin/v1/runtime/rollback",
        json!({"expected_revision":1}),
        200,
    );
    let restored = read();
    assert_eq!(restored["config"], initial["config"]);
    assert_eq!(restored["revision"], 2);

    let order = json!({
        "expected_revision": 2,
        "changes":{"router":{"qos":{
            "preempt_orders":{"fast":["standby:1", "standby"]},
            "rebalance":{"tier_sustain_ms":300,"tier_cooldown_ms":1500}
        }}}
    });
    call("POST", "/admin/v1/runtime/validate", order.clone(), 200);
    assert_eq!(read()["revision"], 2);
    call("PATCH", endpoint, order.clone(), 200);
    call("PATCH", endpoint, order, 409);
    let tuned = read();
    let qos = &tuned["config"]["router"]["qos"];
    assert_eq!(
        qos["groups"][0]["borrowing"]["preempt_order"],
        json!(["standby:1", "standby"])
    );
    assert_eq!(
        qos["groups"][1],
        initial["config"]["router"]["qos"]["groups"][1]
    );
    assert_eq!(qos["rebalance"]["tier_cooldown_ms"], 1500);
    call(
        "POST",
        "/admin/v1/runtime/rollback",
        json!({"expected_revision":3}),
        200,
    );
    assert_eq!(read()["config"], initial["config"]);

    let snapshot = || call("GET", "/admin/v1/cluster", Value::Null, 200);
    let status = snapshot();
    let decoder = |status: &Value| {
        status["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|n| n["replicas"].as_array().unwrap())
            .find(|r| r["tier"] == "fast")
            .unwrap()
            .clone()
    };
    let d = decoder(&status);
    let update = |flags: &[&str]| {
        let mut args = vec![
            "admin".into(),
            "--master-http".into(),
            admin_url.into(),
            "resource".into(),
            d["replica_id"].to_string(),
            d["role_generation"].to_string(),
        ];
        args.extend(flags.iter().map(|s| s.to_string()));
        let (status, reply) = run_admin_cmd(&args);
        assert!(status.success(), "{reply}");
        decoder(&snapshot())["resource"].clone()
    };
    let pinned = update(&["--lock-role", "--unlock-tier", "--no-preemptible"]);
    assert_eq!(pinned["role_locked"], true);
    assert_eq!(pinned["tier_locked"], false);
    assert_eq!(pinned["preemptible"], false);
    let unlocked = update(&["--unlock", "--preemptible", "--adopt-current"]);
    assert_eq!(unlocked["role_locked"], false);
    assert_eq!(unlocked["base_tier"], "fast");
}

#[test]
fn live_generation_reaches_managed_preprocessor_and_reset_restores_it() {
    let dir = std::env::temp_dir().join(format!(
        "keel-live-{}-{}",
        std::process::id(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&dir).unwrap();
    let admin = SocketAddr::from(([127, 0, 0, 1], reserve_free_port()));
    let gateway = SocketAddr::from(([127, 0, 0, 1], reserve_free_port()));
    let link = reserve_free_port();
    let master_path = dir.join("master.toml");
    let node_path = dir.join("node.toml");
    fs::write(
        &master_path,
        format!(
            r#"
[cluster]
link_listen="tcp:127.0.0.1:{link}"
admin_bind="{admin}"
[gateway]
bind="{gateway}"
with_preprocess=false
[model]
mock=true
[roles.hybrid]
with_preprocess=true
chunk_cache_bytes="8MiB"
"#
        ),
    )
    .unwrap();
    fs::write(
        &node_path,
        format!(
            r#"
[node]
master="master@tcp:127.0.0.1:{link}"
name="local"
role_hint="hybrid"
[node.lifecycle]
shutdown_timeout_secs=4
"#
        ),
    )
    .unwrap();
    let mut master = ChildGuard::spawn(
        "master",
        &[
            "master".into(),
            "--config".into(),
            master_path.display().to_string(),
        ],
    );
    wait_http_status(
        admin,
        "/health",
        200,
        Duration::from_secs(10),
        &mut [&mut master],
    );
    let mut node = ChildGuard::spawn(
        "node",
        &[
            "node".into(),
            "--config".into(),
            node_path.display().to_string(),
        ],
    );
    wait_http_status(
        gateway,
        "/ready",
        200,
        Duration::from_secs(15),
        &mut [&mut master, &mut node],
    );
    let client = keel_gateway::AdminHttpClient::from_addr(admin);
    for (method, path, delta, revision, tokens, tools_ok) in [
        (
            "PATCH",
            "/admin/v1/runtime",
            json!({"expected_revision":0,"changes":{
               "generation":{"max_tokens":2,"schema_limits":{"max_tools":3}},
               "node_overrides":{"local":{"stream_min_tokens":2,"batch":{"disable_lookahead":true}}}
            }}),
            1,
            2,
            false,
        ),
        (
            "POST",
            "/admin/v1/runtime/reset",
            json!({"expected_revision":1}),
            2,
            8,
            true,
        ),
    ] {
        let (status, body) = client
            .request(method, path, Some(&delta.to_string()))
            .unwrap();
        assert_eq!(status, 200, "{body}");
        let deadline = Instant::now() + Duration::from_secs(6);
        loop {
            let (_, body) = client
                .request("GET", "/admin/v1/runtime/nodes", None)
                .unwrap();
            let state: Value = serde_json::from_str(&body).unwrap();
            let row = &state["nodes"][0];
            if row["target"]["revision"] == revision
                && row["name"] == "local"
                && row["status"] == "applied"
            {
                break;
            }
            assert!(Instant::now() < deadline, "{state}");
            thread::sleep(Duration::from_millis(20));
        }
        let four_tools: Vec<Value> = (0..4)
            .map(|i| json!({"name":format!("t_{i}"),"input_schema":{"type":"object"}}))
            .collect();
        let count_body = json!({
            "model":"deepseek-flash",
            "messages":[{"role":"user","content":"Hello"}],
            "tools":four_tools
        })
        .to_string();
        let count_reply = http_request(
            gateway,
            "POST",
            "/v1/messages/count_tokens",
            &[
                ("Content-Type", "application/json"),
                ("anthropic-version", "2023-06-01"),
            ],
            Some(count_body.as_bytes()),
        );
        if tools_ok {
            assert_eq!(count_reply.status, 200, "{}", count_reply.body_text());
        } else {
            assert_eq!(count_reply.status, 400, "{}", count_reply.body_text());
            assert!(
                count_reply.body_text().contains("tool count exceeds 3"),
                "{}",
                count_reply.body_text()
            );
        }
        let body=json!({"model":"deepseek-flash","messages":[{"role":"user","content":"Hello"}],"max_tokens":8}).to_string();
        let response = http_request(
            gateway,
            "POST",
            "/v1/chat/completions",
            &[("Content-Type", "application/json")],
            Some(body.as_bytes()),
        );
        assert_eq!(response.status, 200);
        let reply: Value = serde_json::from_slice(&response.body).unwrap();
        assert_eq!(reply["usage"]["completion_tokens"], tokens, "{reply}");
        master.assert_alive();
        node.assert_alive();
    }
    assert!(node.terminate_and_wait(Duration::from_secs(10)).success());
    let (status, operations) = client.request("GET", "/admin/v1/operations", None).unwrap();
    assert_eq!(status, 200);
    let ops: Value = serde_json::from_str(&operations).unwrap();
    assert!(
        ops.as_array()
            .unwrap()
            .iter()
            .any(|op| op["origin"] == "NodeAgent" && op["state"] == "Succeeded"),
        "{operations}"
    );
    assert!(master.terminate_and_wait(Duration::from_secs(10)).success());
    remove_dir_quiet(&dir);
}

#[test]
fn distributed_step_group_serves_once_and_retires_when_a_worker_leaves() {
    let dir = std::env::temp_dir().join(format!(
        "keel-members-{}-{}",
        std::process::id(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&dir).unwrap();
    let admin = SocketAddr::from(([127, 0, 0, 1], reserve_free_port()));
    let gateway = SocketAddr::from(([127, 0, 0, 1], reserve_free_port()));
    let link = reserve_free_port();
    let rendezvous = reserve_free_port();
    let config = dir.join("master.toml");
    fs::write(
        &config,
        format!(
            r#"
[cluster]
link_listen="tcp:127.0.0.1:{link}"
admin_bind="{admin}"
[gateway]
bind="{gateway}"
with_preprocess=false
[model]
mock=true
startup_timeout_secs=12
[[roles.groups]]
name="pipeline"
members=[{{node="west", gpus=2}},{{node="east",gpus=2}}]
rendezvous="127.0.0.1:{rendezvous}"
[roles.groups.template]
role="hybrid"
parallelism={{tp=2,pp=2}}
with_preprocess=true
chunk_cache_bytes="4MiB"
"#
        ),
    )
    .unwrap();
    let mut master = ChildGuard::spawn(
        "master",
        &[
            "master".into(),
            "--config".into(),
            config.display().to_string(),
        ],
    );
    wait_http_status(
        admin,
        "/health",
        200,
        Duration::from_secs(10),
        &mut [&mut master],
    );
    let node = |name: &'static str| {
        let path = dir.join(format!("{name}.toml"));
        fs::write(
            &path,
            format!(
                r#"
[node]
master="master@tcp:127.0.0.1:{link}"
name="{name}"
worker_threads=2
heartbeat_interval_ms=100
[node.lifecycle]
shutdown_timeout_secs=4
"#
            ),
        )
        .unwrap();
        ChildGuard::spawn(
            name,
            &["node".into(), "--config".into(), path.display().to_string()],
        )
    };
    let mut east = node("east");
    wait_http_status(
        gateway,
        "/ready",
        503,
        Duration::from_secs(10),
        &mut [&mut master, &mut east],
    );
    let mut west = node("west");
    wait_http_status(
        gateway,
        "/ready",
        200,
        Duration::from_secs(20),
        &mut [&mut master, &mut west, &mut east],
    );
    let client = keel_gateway::AdminHttpClient::from_addr(admin);
    let (status, body) = client.request("GET", "/admin/v1/cluster", None).unwrap();
    assert_eq!(status, 200);
    let status: Value = serde_json::from_str(&body).unwrap();
    let nodes = status["nodes"].as_array().unwrap();
    assert_eq!(nodes.len(), 2);
    let epoch = &nodes[0]["members"][0]["epoch"];
    assert_ne!(epoch.as_u64().unwrap(), 0);
    for n in nodes {
        let member = &n["members"][0];
        assert_eq!(&member["epoch"], epoch);
        assert_eq!(member["group"], "pipeline");
        assert_eq!(member["parallelism"]["pp"], 2);
        assert_eq!(
            n["replicas"].as_array().unwrap().len(),
            usize::from(n["name"] == "west")
        );
    }
    let exercise = || {
        thread::scope(|scope| {
            for i in 0..4 {
                scope.spawn(move || {
                    let body = json!({
                        "model": "deepseek-flash",
                        "messages": [{"role": "user", "content": format!("Hello {i}")}],
                        "max_tokens": 8
                    })
                    .to_string();
                    let response = http_request(
                        gateway,
                        "POST",
                        "/v1/chat/completions",
                        &[],
                        Some(body.as_bytes()),
                    );
                    assert_eq!(response.status, 200, "{}", response.body_text());
                    let reply: Value = serde_json::from_slice(&response.body).unwrap();
                    assert_eq!(reply["usage"]["completion_tokens"], 8, "{reply}");
                });
            }
        });
    };
    exercise();
    let (code, op) = client
        .request(
            "POST",
            "/admin/v1/nodes/east/restart-workload",
            Some(r#"{"cache":"discard","timeout_ms":10000}"#),
        )
        .unwrap();
    assert_eq!(code, 202, "{op}");
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let (_, body) = client.request("GET", "/admin/v1/cluster", None).unwrap();
        let snapshot: Value = serde_json::from_str(&body).unwrap();
        let active = snapshot["nodes"].as_array().unwrap();
        if active.len() == 2
            && active.iter().all(|n| {
                n["lifecycle"] == "Active"
                    && n["assignment_generation"] == 2
                    && n["members"][0]["epoch"].as_u64() == Some(epoch.as_u64().unwrap() + 1)
            })
        {
            break;
        }
        assert!(Instant::now() < deadline, "group restart stalled: {body}");
        thread::sleep(Duration::from_millis(50));
    }
    wait_http_status(
        gateway,
        "/ready",
        200,
        Duration::from_secs(10),
        &mut [&mut master, &mut west, &mut east],
    );
    exercise();
    assert!(east.terminate_and_wait(Duration::from_secs(15)).success());
    wait_http_status(
        gateway,
        "/ready",
        503,
        Duration::from_secs(10),
        &mut [&mut master, &mut west],
    );
    assert!(west.terminate_and_wait(Duration::from_secs(10)).success());
    assert!(master.terminate_and_wait(Duration::from_secs(10)).success());
    remove_dir_quiet(&dir);
}

#[test]
fn heterogeneous_hybrid_tiers_select_their_own_cache_domains() {
    let dir = std::env::temp_dir().join(format!(
        "keel-heterogeneous-{}-{}",
        std::process::id(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&dir).unwrap();
    let admin = SocketAddr::from(([127, 0, 0, 1], reserve_free_port()));
    let gateway = SocketAddr::from(([127, 0, 0, 1], reserve_free_port()));
    let link = reserve_free_port();
    let config = dir.join("master.toml");
    fs::write(
        &config,
        format!(
            r#"
[cluster]
link_listen="tcp:127.0.0.1:{link}"
admin_bind="{admin}"
[gateway]
bind="{gateway}"
default_tier="fast"
with_preprocess=false
[model]
mock=true
[[roles.groups]]
name="short"
members=[{{node="mixed",gpus=4}}]
[roles.groups.template]
role="hybrid"
tier="fast"
parallelism={{tp=4}}
with_preprocess=true
chunk_cache_bytes="4MiB"
host_local_slots=32
[[roles.groups]]
name="long"
members=[{{node="mixed",gpus=8}}]
[roles.groups.template]
role="hybrid"
tier="long"
parallelism={{tp=8,dcp=4}}
host_local_slots=32
"#
        ),
    )
    .unwrap();
    let mut master = ChildGuard::spawn(
        "master",
        &[
            "master".into(),
            "--config".into(),
            config.display().to_string(),
        ],
    );
    wait_http_status(
        admin,
        "/health",
        200,
        Duration::from_secs(10),
        &mut [&mut master],
    );
    let node_config = dir.join("mixed.toml");
    fs::write(&node_config, format!("[node]\nmaster='master@tcp:127.0.0.1:{link}'\nname='mixed'\nworker_threads=2\n[node.lifecycle]\nshutdown_timeout_secs=5\n")).unwrap();
    let mut node = ChildGuard::spawn(
        "mixed",
        &[
            "node".into(),
            "--config".into(),
            node_config.display().to_string(),
        ],
    );
    wait_http_status(
        gateway,
        "/ready",
        200,
        Duration::from_secs(15),
        &mut [&mut master, &mut node],
    );
    let status: Value =
        serde_json::from_slice(&http_request(admin, "GET", "/admin/v1/cluster", &[], None).body)
            .unwrap();
    let replicas = status["nodes"][0]["replicas"].as_array().unwrap();
    assert_eq!(replicas.len(), 2);
    let identities: Vec<_> = replicas
        .iter()
        .map(|r| &r["execution"]["identity"])
        .collect();
    assert_ne!(
        identities[0]["prefix_fingerprint"],
        identities[1]["prefix_fingerprint"]
    );
    let body = json!({"model":"deepseek-flash","messages":[{"role":"user","content":"One prompt, separate cache domains"}],"max_tokens":4}).to_string();
    for tier in ["fast", "long", "fast", "long"] {
        let reply = http_request(
            gateway,
            "POST",
            "/v1/chat/completions",
            &[("x-keel-tier", tier)],
            Some(body.as_bytes()),
        );
        assert_eq!(reply.status, 200, "{}", reply.body_text());
        let json: Value = serde_json::from_slice(&reply.body).unwrap();
        assert_eq!(json["usage"]["completion_tokens"], 4);
    }
    assert!(node.terminate_and_wait(Duration::from_secs(10)).success());
    assert!(master.terminate_and_wait(Duration::from_secs(10)).success());
    remove_dir_quiet(&dir);
}

#[test]
fn managed_hooks_follow_restarts_and_release_anonymous_storage_on_sigterm() {
    run_managed_hooks("sigterm")
}

#[test]
fn managed_hooks_follow_admin_shutdown() {
    run_managed_hooks("admin_shutdown")
}

fn run_managed_hooks(reason: &str) {
    let root = std::env::var_os("KEEL_TEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let dir = root.join(format!(
        "keel-hooks-{}-{}",
        std::process::id(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).unwrap();
    let admin = SocketAddr::from(([127, 0, 0, 1], reserve_free_port()));
    let gateway = SocketAddr::from(([127, 0, 0, 1], reserve_free_port()));
    let link = reserve_free_port();
    let master_path = dir.join("master.toml");
    let node_path = dir.join("node.toml");
    let log = dir.join("events");
    let storage = dir.join("kv");
    fs::write(
        &master_path,
        format!(
            r#"
[cluster]
link_listen="tcp:127.0.0.1:{link}"
admin_bind="{admin}"
[gateway]
bind="{gateway}"
with_preprocess=false
[model]
mock=true
[roles.hybrid]
with_preprocess=true
chunk_cache_bytes="8MiB"
[[hooks]]
name="master-ready"
event="service.ready"
type="exec"
command=["/bin/grep","-q","service.ready"]
"#
        ),
    )
    .unwrap();
    let mut config = format!(
        r#"
[node]
master="master@tcp:127.0.0.1:{link}"
name="local"
role_hint="hybrid"
[node.lifecycle]
shutdown_timeout_secs=8
shutdown_hook_reserve_secs=2
[[hardware.storage]]
path="{}"
scope="local"
file_lifetime="ephemeral"
max_bytes="64MiB"
"#,
        storage.display()
    );
    for (event, mode) in [
        ("workload.starting", "gate"),
        ("storage.opened", "async"),
        ("workload.ready", "async"),
        ("workload.stopping", "wait"),
        ("storage.released", "wait"),
        ("workload.stopped", "wait"),
        ("service.stopping", "wait"),
        ("service.stopped", "wait"),
    ] {
        config.push_str(&format!(
            r#"
[[hooks]]
name="{event}"
event="{event}"
mode="{mode}"
type="exec"
command=["/bin/sh","-c","/bin/cat >> \"$1\"","record","{}"]
timeout_secs=2
"#,
            log.display()
        ));
    }
    config.push_str(&format!(
        "[hooks.filter]\nreason=['{reason}']\noutcome=['graceful']\n"
    ));
    fs::write(&node_path, config).unwrap();
    let mut master = ChildGuard::spawn(
        "master",
        &[
            "master".into(),
            "--config".into(),
            master_path.display().to_string(),
        ],
    );
    wait_http_status(
        admin,
        "/health",
        200,
        Duration::from_secs(10),
        &mut [&mut master],
    );
    let mut node = ChildGuard::spawn(
        "node",
        &[
            "node".into(),
            "--config".into(),
            node_path.display().to_string(),
        ],
    );
    wait_http_status(
        gateway,
        "/ready",
        200,
        Duration::from_secs(15),
        &mut [&mut master, &mut node],
    );
    let client = keel_gateway::AdminHttpClient::from_addr(admin);
    let deadline = Instant::now() + Duration::from_secs(6);
    loop {
        let (code, body) = client
            .request("GET", "/admin/v1/runtime/hooks", None)
            .unwrap();
        assert_eq!(code, 200, "{body}");
        let status: Value = serde_json::from_str(&body).unwrap();
        assert!(!body.contains("/bin/"));
        if status["hooks"][0]["state"]["succeeded"] == 1
            && status["nodes"][0]["hooks"][0]["succeeded"] == 1
        {
            break;
        }
        assert!(Instant::now() < deadline, "{status}");
        thread::sleep(Duration::from_millis(50));
    }
    let (code, response) = run_admin_cmd(&[
        "admin".into(),
        "--master-http".into(),
        format!("http://{admin}"),
        "restart-workload".into(),
        "local".into(),
        "--cache".into(),
        "discard".into(),
        "--wait".into(),
    ]);
    assert!(code.success(), "{response}");
    assert_eq!(fs::read_dir(&storage).unwrap().count(), 0);
    if reason == "sigterm" {
        assert!(node.terminate_and_wait(Duration::from_secs(12)).success());
    } else {
        let (code, response) = run_admin_cmd(&[
            "admin".into(),
            "--master-http".into(),
            format!("http://{admin}"),
            "shutdown".into(),
            "local".into(),
            "--cache".into(),
            "discard".into(),
            "--wait".into(),
        ]);
        assert!(code.success(), "{response}");
        let until = Instant::now() + Duration::from_secs(12);
        loop {
            if let Some(status) = node.child.as_mut().unwrap().try_wait().unwrap() {
                assert!(status.success());
                node.child.take();
                break;
            }
            assert!(Instant::now() < until, "node did not exit after shutdown");
            thread::sleep(Duration::from_millis(20));
        }
    }
    let events: Vec<Value> = fs::read_to_string(&log)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let ordered: Vec<_> = events
        .iter()
        .map(|v| v["event"].as_str().unwrap())
        .filter(|e| !matches!(*e, "storage.opened" | "workload.ready"))
        .collect();
    assert_eq!(
        ordered,
        [
            "workload.starting",
            "workload.stopping",
            "storage.released",
            "workload.stopped",
            "workload.starting",
            "service.stopping",
            "workload.stopping",
            "storage.released",
            "workload.stopped",
            "service.stopped"
        ],
        "{events:#?}"
    );
    let last = &events.last().unwrap()["payload"];
    assert_eq!(last["storage"][0]["released"], true);
    assert_eq!(last["storage"][0]["owned"], true);
    assert_eq!(last["drain_completed"], true);
    assert_ne!(last["generation"], events[0]["payload"]["generation"]);
    assert_eq!(fs::read_dir(&storage).unwrap().count(), 0);
    assert!(master.terminate_and_wait(Duration::from_secs(10)).success());
    remove_dir_quiet(&dir);
}
