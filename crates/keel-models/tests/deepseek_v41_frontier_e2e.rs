//! End-to-end verification for model KV Pages & Request Frontiers:
//! - Two-turn multi-turn Mock HTTP E2E across Local, Hybrid, Direct P/D, and Staged P/D
//!   with host frontier retention enabled (including host-only with 0 regular host KV slots)
//! - Partial branch fork inside a sealed full page (plane-aware clone without sharing old key)
//! - 32-token suffix with no SWA frontier -> 0 SWA-miss replay backup
//! - 140-token vs 141-token suffix Late/Draft pruning policy
//! - Optional frontier save backpressure never starving mandatory P/D
//! - Optional frontier load failure recovery (fence, discard, replan from R, never report projected hit)
//! - Cascading anchor eviction invalidating dependent host frontiers; zero GPU checkpoints; zero Storage
//! - DEEPSEEK_V41 config validation (default 0, colocated max-merge, sub-group rejection, handoff_slots separation)

use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc as std_mpsc;
use std::thread;
use std::time::{Duration, Instant};

use keel_engine::{
    CacheControl, DefaultPolicy, Domain, ExternalAdmit, HostFrontierArena, HostFrontierConfig,
    KvBacking, KvPool, KvPoolSpec, Layouts, LocalCache, LogicalAnchor, LogicalCopy, Notice, Output,
    PersistentCapacity, Replica, ReplicaConfig, Request, SessionDriver as EngineClient, SlotRef,
    TransferPlan,
};
#[path = "common/frontier.rs"]
mod frontier;
use keel_engine_mock::{MockConfig, run_slave_with_restore_hook};
use keel_engine_protocol::{ClientConfig, KindId, SamplingParams, SlaveListener};
use keel_gateway::{
    HttpConfig, HttpServer, MediaStash, PreprocessWorker, PreprocessWorkerSource, ReqIdGenerator,
    ResponseStreamMux, RouterBridge,
};
use keel_link::{EndpointOpts, Link, LinkConfig};
use keel_models::deepseek_v41::config::{
    ByteSize, DEEPSEEK_V41_FLASH_FRONTIER_GROUP_BYTES_PER_RANK, DeepSeekV41NodeAssigner,
    MasterConfig, deepseek_v41_flash_frontier_group_bytes,
};
use keel_models::deepseek_v41::replay::FEATURE_DEEPSEEK_V41_FRONTIER_RESTORE;
use keel_models::deepseek_v41::serving::{
    DeepSeekV41GatewayConfig, DeepSeekV41GatewayHandler, DeepSeekV41OutputFactory,
};
use keel_models::deepseek_v41::serving_codec::DeepSeekV41PreprocessHandler;
use keel_models::deepseek_v41::wire::{FrontierLimits, mock_restore_validator};
use keel_models::deepseek_v41::{DeepseekV41, Policy, tokens};
use keel_multithread::{LaneConfig, Pool, PoolConfig};
use keel_node::{
    FrontierBudgetConfig, FrontierTierPlan, HostPoolAttachment, ManagedReplicaSpec, NodeMaster,
    NodeMasterConfig, NodeMasterSource, PoolBuilder, StreamOutputFactory,
};
use keel_pages::{
    FrontierCommit, FrontierNodeId, FrontierPoint, FrontierRouteTier, FrontierTier, GroupIntervals,
    ReserveFrontierOutcome, ReserveFrontierReq, ResidualValidity, ValidInterval,
};
use keel_qos::QosPolicy;
use keel_router::wire::{PreprocessWorkerInfo, RegisterNodeReq};
use keel_router::{
    CacheTier, ClusterState, HardwareInventory, IncarnationId, NodeAssigner, NodeId, NodeLifecycle,
    NodeState, ReplicaRole, Router, RouterConfig, RouterEndpoint, RouterSource, TierId,
};
use keel_runtime::sync::oneshot;
use keel_runtime::{Cx, Flow, LoopConfig, Registrar, Runtime, Source};
use keel_scheduling::kv::{
    FrontierCandidate, GroupRange, GroupRanges, RestorePolicy, TailCopySource, plan_restore,
};
use keel_scheduling::prefix::{KeySalt, page_keys};
use keel_stream::StreamConfig;
use keel_transport::{Fabric, HostOpts};
use serde_json::{Value, json};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);
const SYNTH_VOCAB_SIZE: u32 = 272;

fn fixture_caps(config: &MockConfig) -> keel_engine_protocol::Capabilities {
    use keel_engine::ReplayAdapter;
    let mut caps = config.capabilities();
    caps.replay = Some(keel_models::deepseek_v41::replay::Replay::default().requirements(&caps));
    caps
}

fn fixture_policy(page_tokens: u32, support_spec: bool) -> RestorePolicy {
    RestorePolicy::from_caps(&fixture_caps(&MockConfig {
        page_tokens,
        support_spec,
        ..Default::default()
    }))
}

fn write_synthetic_deepseek_v41_checkpoint() -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "keel-deepseek-v41-frontier-e2e-{}-{}",
        std::process::id(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).expect("create synthetic checkpoint dir");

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
    let specials = [
        tokens::BOS,
        tokens::EOS,
        tokens::THINK,
        tokens::ASSISTANT,
        tokens::DSML,
        tokens::IMAGE,
        tokens::SYSTEM,
        tokens::USER,
        tokens::REMINDER,
        "<｜action｜>",
        "<｜query｜>",
        "<｜authority｜>",
        "<｜domain｜>",
        "<｜title｜>",
        "<｜read_url｜>",
        tokens::END_THINK,
    ];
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
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": []
        }
    });
    let config_json = json!({
        "model_type": "deepseek_v41",
        "bos_token_id": 256,
        "eos_token_id": 257,
        "image_token_id": 261,
        "text_config": {
            "vocab_size": SYNTH_VOCAB_SIZE,
            "max_position_embeddings": 8192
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
    .unwrap();
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec(&tokenizer_json).unwrap(),
    )
    .unwrap();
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

fn spawn_mock_engine_client(mut cfg: MockConfig) -> EngineClient {
    cfg.extensions.extend(frontier::descriptors(true));
    let validate = mock_restore_validator(FrontierLimits {
        sliding_window: 128,
        expected_c2_mask: 7,
        has_draft: cfg.support_spec,
    });
    let path = std::env::temp_dir().join(format!(
        "keel-deepseek-v41-fr-mock-{}-{}.sock",
        std::process::id(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_file(&path);
    let listener = SlaveListener::bind(&path).expect("bind mock SlaveListener");
    let path_bg = path.clone();
    thread::spawn(move || {
        if let Ok(conn) = listener.accept() {
            let _ = run_slave_with_restore_hook(cfg, conn, validate);
        }
        let _ = fs::remove_file(&path_bg);
    });
    EngineClient::connect(&path, ClientConfig::default()).expect("connect mock engine client")
}

#[expect(
    clippy::too_many_arguments,
    reason = "fixture varies each replica resource independently"
)]
fn build_mock_frontier_replica(
    cfg: MockConfig,
    fabric: &Arc<Fabric>,
    layouts: &Arc<Layouts>,
    local_cache: Arc<LocalCache>,
    role: ReplicaRole,
    ep_name: &str,
    every_page_slots: u32,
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
            handoff_slots: 8,
            align: 64,
            backing: KvBacking::default(),
            next_pool: None,
        },
    )
    .expect("alloc and attach mock KvPool");
    let mut slots_per_kind = vec![every_page_slots];
    if caps.kv_kinds.len() > 1 {
        slots_per_kind.push(8);
    }
    let mut builder = Replica::builder(
        client,
        kv_pool,
        local_cache,
        fabric.clone(),
        layouts.clone(),
        Box::new(DefaultPolicy {
            lookahead: false,
            ..Default::default()
        }),
        ReplicaConfig {
            decode_pages: 8,
            grant_pages: 8,
            grow_watermark: 1,
            next_pool: None,
        },
    );
    if enable_vision {
        builder = builder.component(keel_engine::MediaComponent::new(1 << 20));
    }
    let mut replica = keel_models::deepseek_v41::engine::compose_deepseek_v41_replica(
        builder,
        &keel_models::deepseek_v41::engine::DeepSeekV41EngineSpec::default(),
    )
    .expect("compose deepseek_v41 mock replica");
    replica
        .set_replay_adapter(keel_models::deepseek_v41::replay::Replay::default())
        .unwrap();
    ManagedReplicaSpec {
        replica,
        role,
        tier: role.can_decode().then(|| TierId::new("default")),
        ep_name: ep_name.to_owned(),
        slots_per_kind,
        role_rebuilder: None,
        cold_rebuilder: None,
    }
}

fn send_http_post(addr: SocketAddr, path: &str, body: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).expect("connect gateway HTTP");
    stream
        .set_read_timeout(Some(Duration::from_secs(20)))
        .expect("set_read_timeout");
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes()).expect("write HTTP req");
    let mut resp = String::new();
    stream.read_to_string(&mut resp).expect("read HTTP resp");
    let status = resp
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    let body_part = resp
        .split_once("\r\n\r\n")
        .map_or("", |(_, b)| b)
        .to_owned();
    (status, body_part)
}

struct RegisteredNodeSource {
    inner: NodeMasterSource,
    flag: Arc<AtomicBool>,
}

impl Source for RegisteredNodeSource {
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn attach(&mut self, reg: &mut Registrar<'_>) -> std::io::Result<()> {
        self.inner.attach(reg)
    }
    fn drive(&mut self, cx: &mut Cx<'_>) -> Flow {
        let flow = self.inner.drive(cx);
        if self.inner.inner().is_registered() {
            self.flag.store(true, Ordering::Release);
        }
        flow
    }
    fn detach(&mut self, reg: &mut Registrar<'_>) {
        self.inner.detach(reg);
    }
}

#[derive(Default, Debug, Clone, Copy)]
struct FrontierProgress {
    metrics: keel_scheduling::metrics::FrontierObservabilityMetrics,
    leases: usize,
    checkpoints: usize,
}

struct FrontierMetricsSource {
    inner: RouterSource<QosPolicy>,
    progress: Arc<parking_lot::Mutex<FrontierProgress>>,
}

impl Source for FrontierMetricsSource {
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn attach(&mut self, reg: &mut Registrar<'_>) -> std::io::Result<()> {
        self.inner.attach(reg)
    }
    fn drive(&mut self, cx: &mut Cx<'_>) -> Flow {
        let flow = self.inner.drive(cx);
        let router = self.inner.inner().router();
        let status = router.admin_cluster_status();
        *self.progress.lock() = FrontierProgress {
            metrics: status.frontier_metrics,
            leases: router.cache().live_lease_count(),
            checkpoints: router.cache().total_gpu_checkpoints(),
        };
        flow
    }
    fn detach(&mut self, reg: &mut Registrar<'_>) {
        self.inner.detach(reg);
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ClusterTopology {
    Hybrid,
    DirectPd,
    StagedPd,
}

fn run_two_turn_cluster_frontier_case(
    label: &str,
    topology: ClusterTopology,
    regular_host_slots: u32,
    local_frontier_bytes: u64,
    pool_frontier_bytes: u64,
    expect_backpressure_skip: bool,
    with_media: bool,
) -> keel_scheduling::metrics::FrontierObservabilityMetrics {
    let make_fabric = |name: &str| {
        keel_node::connect::build_fabric(None, name, None, false, &[], false)
            .expect("create mock node fabric")
    };
    let ckpt_dir = write_synthetic_deepseek_v41_checkpoint();
    let model_id = format!("deepseek-v4.1-fr-{label}");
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

    let page_tokens = 16u32;
    let mock_cfg = MockConfig {
        model_id: model_id.clone(),
        page_tokens,
        vocab_size: SYNTH_VOCAB_SIZE,
        sample_vocab: Some(94),
        max_seqs: 8,
        max_batch_tokens: 512,
        max_queue_depth: 2,
        has_boundary: false,
        has_handoff: true,
        reusable_frontier: true,
        support_spec: false,
        extra_features: if with_media {
            vec![
                FEATURE_DEEPSEEK_V41_FRONTIER_RESTORE.into(),
                keel_engine_protocol::VISION_BATCH_V1.into(),
            ]
        } else {
            vec![FEATURE_DEEPSEEK_V41_FRONTIER_RESTORE.into()]
        },
        ..MockConfig::default()
    };
    let mock_caps = fixture_caps(&mock_cfg);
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
        name: format!("deepseek-v41-fr-{label}"),
        ..LinkConfig::default()
    })
    .expect("create Link");
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let pp_ep = link
        .endpoint("preprocess", EndpointOpts::default())
        .unwrap();
    let p_ep = link.endpoint("node-p", EndpointOpts::default()).unwrap();
    let gw_ep = link.endpoint("gateway", EndpointOpts::default()).unwrap();

    let mut qos = QosPolicy::default();
    if topology == ClusterTopology::StagedPd {
        qos.handoff_lead = keel_router::LeadStepHandoffPolicy::post_prefill();
    }
    let router = Router::new(
        qos,
        RouterConfig {
            min_gather_tokens: 0,
            min_frontier_branch_tokens: 0,
            ..RouterConfig::default()
        },
    );
    let router_svc = RouterEndpoint::new(router, link.clone(), router_ep);
    let progress = Arc::new(parking_lot::Mutex::new(FrontierProgress::default()));
    let router_src = FrontierMetricsSource {
        inner: RouterSource::new(router_svc, Duration::from_millis(5)),
        progress: progress.clone(),
    };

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
    let output_factory: Arc<dyn StreamOutputFactory> =
        Arc::new(DeepSeekV41OutputFactory::new(model.clone()));

    let (p_fabric, p_addr) = make_fabric(&format!("deepseek-v41-fr-p-{label}"));
    let p_layouts = Arc::new(Layouts::default());
    let p_cache = Arc::new(LocalCache::new(domain.clone()));
    let p_pools = PoolBuilder {
        fabric: &p_fabric,
        cache: p_cache.as_ref(),
        layouts: &p_layouts,
        caps: &mock_caps,
    };
    let p_host_pools = if topology == ClusterTopology::Hybrid {
        Vec::new()
    } else if regular_host_slots > 0 || topology == ClusterTopology::StagedPd {
        p_pools
            .host_tiers(keel_node::HostTierPlan {
                local: PersistentCapacity::from_limits(regular_host_slots, None).unwrap(),
                pooled: PersistentCapacity::Slots(0),
                handoff_staging_slots: if topology == ClusterTopology::StagedPd {
                    4
                } else {
                    0
                },
                prefer_locked: false,
            })
            .expect("alloc host tiers")
    } else {
        Vec::new()
    };
    let p_frontier_pools = p_pools
        .frontier_tiers(FrontierTierPlan::from_budget(
            FrontierBudgetConfig::new(local_frontier_bytes, pool_frontier_bytes),
            false,
        ))
        .expect("alloc frontier tiers");

    let p_role = if topology == ClusterTopology::Hybrid {
        ReplicaRole::Hybrid
    } else {
        ReplicaRole::Prefill
    };
    let p_spec = build_mock_frontier_replica(
        mock_cfg.clone(),
        &p_fabric,
        &p_layouts,
        p_cache,
        p_role,
        if topology == ClusterTopology::Hybrid {
            "h0"
        } else {
            "p0"
        },
        64,
        with_media,
    );
    let mut node_p = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-p".into(),
            heartbeat_interval: Duration::from_millis(50),
            stream_config: StreamConfig {
                min_tokens: 1,
                flush: Duration::from_millis(2),
                first_token_immediate: true,
                max_retries: 0,
            },
            preprocess_info: Some(PreprocessWorkerInfo {
                ep_name: "preprocess".into(),
                models: vec![model_id.clone()],
                cpu_cores: 2,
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
    .expect("create node_p")
    .with_frontier_pools(p_frontier_pools)
    .expect("attach frontier pools");
    node_p.start_register().expect("start_register node_p");
    let p_registered = Arc::new(AtomicBool::new(false));

    let d_registered = Arc::new(AtomicBool::new(topology == ClusterTopology::Hybrid));
    let d_src = if topology == ClusterTopology::Hybrid {
        None
    } else {
        let (d_fabric, d_addr) = make_fabric(&format!("deepseek-v41-fr-d-{label}"));
        let d_layouts = Arc::new(Layouts::default());
        let d_cache = Arc::new(LocalCache::new(domain.clone()));
        let d_spec = build_mock_frontier_replica(
            mock_cfg.clone(),
            &d_fabric,
            &d_layouts,
            d_cache,
            ReplicaRole::Decode,
            "d0",
            64,
            false,
        );
        let d_ep = link.endpoint("node-d", EndpointOpts::default()).unwrap();
        let mut node_d = NodeMaster::new(
            NodeMasterConfig {
                control_ep: "node-d".into(),
                heartbeat_interval: Duration::from_millis(50),
                stream_config: StreamConfig {
                    min_tokens: 1,
                    flush: Duration::from_millis(2),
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
            Vec::<HostPoolAttachment>::new(),
            vec![d_spec],
        )
        .expect("create node_d");
        node_d.start_register().expect("start_register node_d");
        Some(RegisteredNodeSource {
            inner: NodeMasterSource::new(node_d),
            flag: d_registered.clone(),
        })
    };

    let (mux, mux_src) = ResponseStreamMux::new(link.clone(), gw_ep);
    let router_bridge = RouterBridge::new(mux, router_addr, Duration::from_secs(10));
    let gw_handler = Arc::new(DeepSeekV41GatewayHandler::from_router(
        DeepSeekV41GatewayConfig::new(vec![model_id.clone()], TierId::new("default")),
        Arc::new(ReqIdGenerator::new(1)),
        router_bridge,
    ));
    let http_server = HttpServer::bind(HttpConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        ..HttpConfig::default()
    })
    .expect("bind HTTP server");
    let http_addr = http_server.local_addr();

    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("cluster"))
        .add_loop(LoopConfig::thread("gateway"))
        .build()
        .expect("build Runtime");
    let mut loops = rt.loops();
    let cluster_loop = loops.next().unwrap().clone();
    let gw_loop = loops.next().unwrap().clone();

    let link_handle = cluster_loop.attach(link.runtime_source(|_, _| Flow::Idle).unwrap());
    let router_handle = cluster_loop.attach(router_src);
    let pp_handle = cluster_loop.attach(PreprocessWorkerSource::new(
        pp_worker,
        Duration::from_secs(60),
        Duration::ZERO,
    ));
    let p_handle = cluster_loop.attach(RegisteredNodeSource {
        inner: NodeMasterSource::new(node_p),
        flag: p_registered.clone(),
    });
    let d_handle = d_src.map(|s| cluster_loop.attach(s));
    let mux_handle = gw_loop.attach(mux_src);

    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let (http_done_tx, http_done_rx) = std_mpsc::channel::<()>();
    let srv_handle = gw_loop.spawn_local(move || async move {
        let _ = http_server
            .serve(
                gw_handler,
                Box::pin(async move {
                    let _ = stop_rx.await;
                }),
            )
            .await;
        let _ = http_done_tx.send(());
    });

    let deadline = Instant::now() + Duration::from_secs(10);
    while (!p_registered.load(Ordering::Acquire) || !d_registered.load(Ordering::Acquire))
        && Instant::now() < deadline
    {
        thread::sleep(Duration::from_millis(10));
    }
    assert!(p_registered.load(Ordering::Acquire), "node_p registered");
    assert!(d_registered.load(Ordering::Acquire), "node_d registered");

    // Turn 1: non-page-aligned prompt generating across a page boundary into an interior partial page
    // (with optional multimodal image span intersecting the mixed prompt+decode page).
    let turn1_content = if with_media {
        let png = tiny_png_rgb(28, 28, [70, 125, 190]);
        let url = format!("data:image/png;base64,{}", base64_encode(&png));
        json!([
            {"type": "text", "text": "A".repeat(31)},
            {"type": "image_url", "image_url": {"url": url}}
        ])
    } else {
        json!("A".repeat(45))
    };
    let req1 = json!({
        "model": model_id,
        "messages": [{"role": "user", "content": turn1_content}],
        "thinking": {"type": "disabled"},
        "max_tokens": 18,
        "temperature": 0.0,
        "stream": false
    })
    .to_string();
    let (st1, body1) = send_http_post(http_addr, "/v1/chat/completions", &req1);
    assert_eq!(st1, 200, "Turn 1 HTTP 200: {body1}");
    let v1: Value = serde_json::from_str(&body1).expect("parse Turn 1 JSON");
    let assistant_reply = v1["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
        .to_owned();
    assert!(
        !assistant_reply.is_empty(),
        "Turn 1 produced output: {body1}"
    );

    // HTTP completion can precede both the remote output copy and the node's
    // heartbeat counters. Observe both cuts and lease retirement before reuse.
    let wait_for_turn = |turn: u64| {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let snapshot = *progress.lock();
            let m = snapshot.metrics;
            let d = m.directory;
            let pd_done = topology == ClusterTopology::Hybrid || m.mandatory_pd_completed >= turn;
            let settled = d.optional_in_flight_writes == 0
                && d.reads_active == 0
                && d.moves_started == d.moves_committed + d.moves_aborted;
            let reported = expect_backpressure_skip || m.optional_frontier_completed >= 2 * turn;
            if snapshot.leases == 0 && settled && reported && pd_done {
                if !expect_backpressure_skip {
                    assert_eq!(d.optional_aborts, 0, "[{label}] turn {turn}: {snapshot:?}");
                    assert_eq!(
                        d.optional_commits_published,
                        2 * turn,
                        "[{label}] each prompt and output cut must be readable: {snapshot:?}"
                    );
                    assert_eq!(snapshot.checkpoints, 0, "[{label}] idle GPU checkpoints");
                }
                return m;
            }
            assert!(
                Instant::now() < deadline,
                "[{label}] turn {turn} not settled: {snapshot:?}"
            );
            thread::sleep(Duration::from_millis(2));
        }
    };
    wait_for_turn(1);

    // Turn 2: multi-turn continuation starting right at Turn 1's interior output cut + new user message.
    let req2 = json!({
        "model": model_id,
        "messages": [
            {"role": "user", "content": turn1_content},
            {"role": "assistant", "content": assistant_reply},
            {"role": "user", "content": "Follow-up turn continuing from interior F"}
        ],
        "thinking": {"type": "disabled"},
        "max_tokens": 6,
        "temperature": 0.0,
        "stream": false
    })
    .to_string();
    let (st2, body2) = send_http_post(http_addr, "/v1/chat/completions", &req2);
    assert_eq!(st2, 200, "Turn 2 HTTP 200: {body2}");
    let v2: Value = serde_json::from_str(&body2).expect("parse Turn 2 JSON");
    assert!(
        !v2["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .is_empty(),
        "Turn 2 produced output"
    );
    let cached_tokens = v2["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or(0);
    assert!(
        cached_tokens > 0,
        "[{label}] Turn 2 must reuse Turn 1 physical pages (cached_tokens={cached_tokens})"
    );

    let metrics = wait_for_turn(2);

    let _ = stop_tx.send(());
    let _ = http_done_rx.recv_timeout(Duration::from_secs(5));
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
    let _ = fs::remove_dir_all(&ckpt_dir);
    metrics
}

#[test]
fn two_turn_host_frontier_local_hybrid_direct_and_staged_pd_zero_regular_host_slots() {
    // 1. Local in-process mode (`LocalCache` + `Replica`) with ZERO regular host KV page slots!
    {
        let mock_cfg = MockConfig {
            model_id: "deepseek-v41-local-frontier".into(),
            page_tokens: 16,
            vocab_size: SYNTH_VOCAB_SIZE,
            sample_vocab: Some(94),
            max_seqs: 4,
            max_batch_tokens: 256,
            max_queue_depth: 2,
            has_boundary: false,
            has_handoff: true,
            reusable_frontier: true,
            support_spec: false,
            extra_features: vec![FEATURE_DEEPSEEK_V41_FRONTIER_RESTORE.into()],
            ..MockConfig::default()
        };
        let caps = fixture_caps(&mock_cfg);
        let domain = Domain::of(&caps);
        let (fabric, _) = keel_node::connect::build_fabric(
            None,
            "deepseek-v41-local-fr",
            None,
            false,
            &[],
            false,
        )
        .unwrap();
        let layouts = Arc::new(Layouts::default());
        let cache = Arc::new(LocalCache::new(domain));
        let arena = HostFrontierArena::alloc(
            &fabric,
            cache.as_ref(),
            &layouts,
            &caps,
            &HostFrontierConfig {
                budget_bytes: 8 << 20,
                opts: HostOpts::default(),
                align: 64,
            },
        )
        .expect("alloc local HostFrontierArena");
        cache
            .register_frontier_pool(&arena, FrontierRouteTier::HostLocal, FrontierNodeId(0))
            .expect("register local frontier pool");
        let mut spec = build_mock_frontier_replica(
            mock_cfg,
            &fabric,
            &layouts,
            cache.clone(),
            ReplicaRole::Hybrid,
            "local0",
            32,
            false,
        );

        struct Collect(Arc<parking_lot::Mutex<Vec<u32>>>);
        impl Output for Collect {
            fn append(&self, _: u32, tokens: &[u32]) -> bool {
                self.0.lock().extend_from_slice(tokens);
                true
            }
            fn finish(&self, _: u32, _: keel_render::FinishReason) -> bool {
                true
            }
        }

        // Turn 1: prompt len 27 (non-aligned, R=16, tail=11), generate 9 tokens -> F=35 (R=32, tail=3).
        let out1 = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let prompt1: Vec<u32> = (1..=27).collect();
        spec.replica
            .submit(Request {
                id: 1,
                tokens: prompt1.clone(),
                media: Vec::new(),
                tenant: b"tenant-a".to_vec(),
                sampling: SamplingParams::default(),
                max_new_tokens: 9,
                priority: 0,
                top_logprobs: None,
                output: Arc::new(Collect(out1.clone())),
                extra: Vec::new(),
            })
            .expect("submit Turn 1");
        let mut done1 = false;
        for _ in 0..200 {
            spec.replica.poll();
            for n in spec.replica.take_notices() {
                if matches!(n, Notice::Finished { id: 1, .. }) {
                    done1 = true;
                }
            }
            if done1 {
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }
        assert!(done1, "Local Turn 1 finished");
        // Drain async local host-frontier capture DMA (live slot already released!).
        for _ in 0..100 {
            spec.replica.poll();
            let _ = spec.replica.take_notices();
            if cache.frontier_metrics().directory.optional_in_flight_writes == 0 {
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }
        let gen1 = out1.lock().clone();
        assert_eq!(gen1.len(), 9);
        let m1 = cache.frontier_metrics();
        assert_eq!(
            m1.directory.optional_in_flight_writes, 0,
            "Local Turn 1 host frontier writes must all settle (metrics={m1:?})"
        );
        assert_eq!(
            m1.generated_pages_sealed, 1,
            "Local Turn 1 must count ONLY generated/mixed page 1 (excluding pure prompt page 0) (metrics={m1:?})"
        );
        assert!(
            m1.directory.optional_commits_published >= 1,
            "Local Turn 1 captured host frontier group (metrics={m1:?})"
        );
        assert_eq!(
            cache.checkpoint_positions(0, 0, u64::MAX).len(),
            0,
            "zero idle GPU checkpoints in LocalCache"
        );

        // Turn 2: continue from Turn 1's interior cut F=35 (`prompt1 || gen1[..8] || suffix`).
        let mut prompt2 = prompt1.clone();
        prompt2.extend_from_slice(&gen1[..8]); // F = 27 + 8 = 35 (interior of partial page 2)
        prompt2.extend_from_slice(&[50, 51, 52, 53]);
        let out2 = Arc::new(parking_lot::Mutex::new(Vec::new()));
        spec.replica
            .submit(Request {
                id: 2,
                tokens: prompt2,
                media: Vec::new(),
                tenant: b"tenant-a".to_vec(),
                sampling: SamplingParams::default(),
                max_new_tokens: 4,
                priority: 0,
                top_logprobs: None,
                output: Arc::new(Collect(out2.clone())),
                extra: Vec::new(),
            })
            .expect("submit Turn 2");
        let mut done2 = false;
        for _ in 0..200 {
            spec.replica.poll();
            for n in spec.replica.take_notices() {
                if matches!(n, Notice::Finished { id: 2, .. }) {
                    done2 = true;
                }
            }
            if done2 {
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }
        assert!(done2, "Local Turn 2 finished");
        let m2 = cache.frontier_metrics();
        assert!(
            m2.exact_frontier_hits_host_local >= 1,
            "Local Turn 2 must hit Turn 1 HostLocal frontier at interior F (metrics={m2:?})"
        );
        assert!(
            m2.partial_page_hits_private_tail >= 1,
            "Local Turn 2 must execute private tail copy (metrics={m2:?})"
        );
        assert!(
            m2.full_page_hits >= 2,
            "Local Turn 2 must hit both sealed full pages (metrics={m2:?})"
        );

        // Branch one row before the saved odd cut. The wire reader must
        // locate the original snapshot even though execution resumes at 34.
        let mut branch = prompt1;
        branch.extend_from_slice(&gen1[..7]);
        branch.push(gen1[7] ^ 1);
        branch.extend_from_slice(&[113, 114, 115]);
        spec.replica
            .submit(Request {
                id: 3,
                tokens: branch,
                media: Vec::new(),
                tenant: b"tenant-a".to_vec(),
                sampling: SamplingParams::default(),
                max_new_tokens: 4,
                priority: 0,
                top_logprobs: None,
                output: Arc::new(Collect(Arc::default())),
                extra: Vec::new(),
            })
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        'branch: loop {
            spec.replica.poll();
            for n in spec.replica.take_notices() {
                match n {
                    Notice::Failed { id: 3, error, .. } => panic!("branch restore: {error}"),
                    Notice::Finished { id: 3, .. } => break 'branch,
                    _ => {}
                }
            }
            assert!(Instant::now() < deadline, "branch restore did not finish");
            thread::sleep(Duration::from_millis(2));
        }
        assert!(
            cache.frontier_metrics().clipped_frontier_hits_host_local
                > m2.clipped_frontier_hits_host_local
        );
    }

    // 2. Hybrid cluster HTTP E2E with BOTH HostLocal & HostPool frontier tiers and ZERO regular host KV slots.
    let m_hybrid = run_two_turn_cluster_frontier_case(
        "hybrid-hostonly",
        ClusterTopology::Hybrid,
        0,
        4 << 20,
        4 << 20,
        false,
        false,
    );
    assert!(
        m_hybrid.allocated_frontier_bytes_host_local > 0
            && m_hybrid.allocated_frontier_bytes_host_pool > 0,
        "Hybrid published both HostLocal & HostPool frontier allocations: {m_hybrid:?}"
    );
    assert!(
        m_hybrid.exact_frontier_hits_host_local + m_hybrid.clipped_frontier_hits_host_local >= 1,
        "Hybrid Turn 2 hit host frontier: {m_hybrid:?}"
    );
    assert!(
        m_hybrid.partial_page_hits_private_tail >= 1,
        "Hybrid Turn 2 executed private tail copy: {m_hybrid:?}"
    );
    assert!(
        m_hybrid.generated_pages_sealed >= 1,
        "Hybrid Turn 1 sealed generated full page: {m_hybrid:?}"
    );
    assert!(
        m_hybrid.optional_frontier_completed >= 1,
        "Hybrid admin frontier_metrics must report optional_frontier_completed > 0: {m_hybrid:?}"
    );

    // 3. Direct P/D cluster HTTP E2E with host frontier retention, ZERO regular host KV page slots,
    //    AND prompt media intersecting the mixed prompt+decode page!
    let m_direct = run_two_turn_cluster_frontier_case(
        "direct-pd-hostonly-mm",
        ClusterTopology::DirectPd,
        0,
        4 << 20,
        4 << 20,
        false,
        true,
    );
    assert!(
        m_direct.exact_frontier_hits_host_local + m_direct.clipped_frontier_hits_host_local >= 1,
        "Direct P/D Turn 2 hit host frontier: {m_direct:?}"
    );
    assert!(
        m_direct.partial_page_hits_private_tail >= 1,
        "Direct P/D Turn 2 executed private tail copy with prompt media: {m_direct:?}"
    );
    assert!(
        m_direct.generated_pages_sealed >= 1,
        "Direct P/D Turn 1 sealed generated full page: {m_direct:?}"
    );
    assert!(
        m_direct.mandatory_pd_completed >= 1 && m_direct.optional_frontier_completed >= 1,
        "Direct P/D admin frontier_metrics must aggregate mandatory_pd_completed and optional_frontier_completed: {m_direct:?}"
    );

    // 4. Staged P/D cluster HTTP E2E with host frontier retention.
    let m_staged = run_two_turn_cluster_frontier_case(
        "staged-pd-frontier",
        ClusterTopology::StagedPd,
        0,
        4 << 20,
        4 << 20,
        false,
        false,
    );
    assert!(
        m_staged.exact_frontier_hits_host_local + m_staged.clipped_frontier_hits_host_local >= 1,
        "Staged P/D Turn 2 hit host frontier: {m_staged:?}"
    );
    assert!(
        m_staged.partial_page_hits_private_tail >= 1,
        "Staged P/D Turn 2 executed private tail copy: {m_staged:?}"
    );
    assert!(
        m_staged.generated_pages_sealed >= 1,
        "Staged P/D Turn 1 sealed generated full page: {m_staged:?}"
    );
    assert!(
        m_staged.mandatory_pd_completed >= 1 && m_staged.optional_frontier_completed >= 1,
        "Staged P/D admin frontier_metrics must aggregate mandatory_pd_completed and optional_frontier_completed: {m_staged:?}"
    );
}

#[test]
fn partial_branch_fork_inside_sealed_full_page_clones_prefix_without_sharing_key() {
    // 1. Verify plane-aware MLA (256+32 B/row) & Index K (64+4 B/row) tail extents for fork at K-R=26 (C1=26, C2=13).
    let packing = Layouts::default();
    keel_models::deepseek_v41::serving::register_packings(&packing).unwrap();
    let mla_fmt = packing
        .packing("nvfp4_b1_planar_288b")
        .planar_tail(64)
        .expect("MLA planar");
    let idx_fmt = packing
        .packing("mxfp4_68b")
        .planar_tail(64)
        .expect("Index planar");
    let mla_geom = keel_pages::Geometry::new(vec![
        keel_pages::Part {
            base: 0,
            len: 64 * 288,
            stride: 64 * 288,
        },
        keel_pages::Part {
            base: 100_000,
            len: 32 * 288,
            stride: 32 * 288,
        },
    ]);
    let idx_geom = keel_pages::Geometry::new(vec![
        keel_pages::Part {
            base: 0,
            len: 64 * 68,
            stride: 64 * 68,
        },
        keel_pages::Part {
            base: 50_000,
            len: 32 * 68,
            stride: 32 * 68,
        },
    ]);
    let (mla_src_ext, _) = mla_fmt
        .tail_extents(&mla_geom, 0, &mla_geom, 0, 26)
        .unwrap();
    assert_eq!(
        mla_src_ext,
        vec![
            (0, 26 * 256),
            (64 * 256, 26 * 32),
            (100_000, 13 * 256),
            (100_000 + 32 * 256, 13 * 32),
        ]
    );
    let (idx_src_ext, _) = idx_fmt
        .tail_extents(&idx_geom, 0, &idx_geom, 0, 26)
        .unwrap();
    assert_eq!(
        idx_src_ext,
        vec![
            (0, 26 * 64),
            (64 * 64, 26 * 4),
            (50_000, 13 * 64),
            (50_000 + 32 * 64, 13 * 4),
        ]
    );

    // 2. Verify LocalCache selects `SealedPageClone` on a fork inside sealed full page 1 `[64..128)`
    //    WITHOUT inserting old page 1's key into the new lease's page table as a shared page!
    let mock_cfg = MockConfig {
        model_id: "deepseek-v41-sealed-fork".into(),
        page_tokens: 64,
        vocab_size: SYNTH_VOCAB_SIZE,
        max_seqs: 4,
        max_batch_tokens: 256,
        has_boundary: false,
        has_handoff: true,
        reusable_frontier: true,
        extra_features: vec![FEATURE_DEEPSEEK_V41_FRONTIER_RESTORE.into()],
        ..MockConfig::default()
    };
    let caps = fixture_caps(&mock_cfg);
    let domain = Domain::of(&caps);
    let (fabric, _) =
        keel_node::connect::build_fabric(None, "deepseek-v41-sealed-fork", None, false, &[], false)
            .unwrap();
    let layouts = Arc::new(Layouts::default());
    let cache = Arc::new(LocalCache::new(domain.clone()));
    let ws = cache
        .add_workspace(&keel_engine::WorkspaceSpec {
            kinds: vec![16, 4],
            next: None,
        })
        .expect("add workspace");
    let arena = HostFrontierArena::alloc(
        &fabric,
        cache.as_ref(),
        &layouts,
        &caps,
        &HostFrontierConfig {
            budget_bytes: 8 << 20,
            opts: HostOpts::default(),
            align: 64,
        },
    )
    .expect("alloc HostFrontierArena");
    cache
        .register_frontier_pool(&arena, FrontierRouteTier::HostLocal, FrontierNodeId(0))
        .expect("register frontier pool");

    // Branch 1: 135 tokens -> seals full page 0 [0..64) and full page 1 [64..128), captures frontier at F=135.
    let branch1: Vec<u32> = (10..145).collect();
    let salt = KeySalt::new(&domain, b"t1");
    let mut keys1 = Vec::new();
    page_keys(&salt, &branch1, &[], &mut keys1);
    assert_eq!(keys1.len(), 2);

    let admit1 = cache
        .admit(&keel_engine::AdmitReq {
            checkpoint: None,
            workspace: ws.pool,
            keys: &keys1,
            use_pages: keel_engine::Use::Best { max: 2 },
            need: &[],
            new_pages: keel_engine::PageGrant::Total(3),
            private: &[(KindId(1), 1)],
            snapshots: None,
            accounted: 0,
        })
        .expect("admit branch 1");
    let seal_prog = cache.seal_range(
        admit1.lease,
        0,
        None,
        None,
        &[(keys1[0], &[]), (keys1[1], &[])],
        true,
    );
    assert_eq!(seal_prog.depth, 2);

    let (res, _copies, commit) = cache
        .reserve_local_frontier_capture(
            &caps,
            FrontierPoint::Output,
            1,
            135,
            2,
            7,
            &[(KindId(0), admit1.tables[0][2])],
            &[(KindId(1), admit1.private[0].1)],
            &keys1,
            &branch1,
            &[],
            b"t1",
            GroupIntervals::from([ValidInterval::new(7, 135); 3]),
            ResidualValidity {
                valid_mask: 0x7,
                complete_at_cut: true,
            },
        )
        .expect("reserve branch 1 frontier");
    cache.finish_local_frontier_capture(admit1.lease, res, Some(commit), 2, true);
    let _ = cache.release(admit1.lease);

    // Branch 2: shares page 0 [0..64) and tokens [64..90) inside sealed page 1, diverges at token 90!
    // Length 140 provides a complete window and 2 full pages (page 0 matches, page 1 diverges).
    let mut branch2 = branch1[..90].to_vec();
    branch2.extend((200..250).map(|x| x as u32));
    let mut keys2 = Vec::new();
    page_keys(&salt, &branch2, &[], &mut keys2);
    assert_eq!(keys2.len(), 2);
    assert_eq!(keys2[0], keys1[0], "page 0 matches");
    assert_ne!(keys2[1], keys1[1], "page 1 diverges");

    let admit2 = cache
        .admit(&keel_engine::AdmitReq {
            checkpoint: None,
            workspace: ws.pool,
            keys: &keys2,
            use_pages: keel_engine::Use::Best { max: 2 },
            need: &[],
            new_pages: keel_engine::PageGrant::Total(2),
            private: &[(KindId(1), 1)],
            snapshots: None,
            accounted: 0,
        })
        .expect("admit branch 2");
    assert_eq!(
        admit2.pages, 1,
        "old sealed page 1 key MUST NOT be shared into branch 2's page table"
    );
    let (plan, copies, tier) = cache
        .plan_and_pin_frontier_restore(
            admit2.lease,
            &caps,
            b"t1",
            &branch2,
            &keys2,
            &[],
            admit2.pages,
        )
        .expect("branch 2 hits sealed-page fork frontier");
    assert_eq!(tier, FrontierTier::HostLocal);
    assert_eq!(plan.protected_end, 64);
    assert_eq!(plan.cursor, 90);
    assert_eq!(plan.tail_copies.len(), 1);
    assert!(matches!(
        plan.tail_copies[0].source,
        TailCopySource::SealedPageClone { .. }
    ));
    assert_eq!(plan.tail_copies[0].valid_tokens, 26);
    assert!(
        copies.iter().any(|c| matches!(
            c.anchor,
            LogicalAnchor::Tail {
                index: 1,
                valid_tokens: 26
            }
        )),
        "plane-aware tail copy clones exactly 26 common rows into fresh writable page 1"
    );
    cache.record_executed_restore(&plan, admit2.pages, Some(tier));
    let m = cache.frontier_metrics();
    assert_eq!(m.partial_page_hits_sealed_fork, 1);
    assert_eq!(m.clipped_frontier_hits_host_local, 1);
    let _ = cache.release(admit2.lease);
}

#[test]
fn suffix_32_no_swa_window_replay_and_140_vs_141_late_draft_policy() {
    let policy = fixture_policy(64, true);

    // 1. 32-token suffix after full-page hit with NO SWA frontier -> 96 protected rows and 32 new rows.
    let no_swa = plan_restore(&policy, 8192 + 32, 8192, &[], &[]);
    assert_eq!(no_swa.cursor, 8096);
    assert_eq!(no_swa.prefill_work, 128);
    assert!(no_swa.frontier.is_none());
    assert_eq!(no_swa.selected_groups_mask, 0);

    let cand = FrontierCandidate {
        generation: 1,
        source_position: 8192,
        common_prefix_end: 8192,
        anchor_incarnation_matches: true,
        fragment: None,
        saved_groups: GroupRanges::from([GroupRange::new(8064, 8192); 3]),
        residual_mask_at_f: 0,
        residual_complete_at_f: false,
        transfer_cost: 0,
    };

    // 2. 140-token suffix -> retains Early + Late + Draft (`drop_late_draft == false`).
    let p140 = plan_restore(&policy, 8192 + 140, 8192, &[], std::slice::from_ref(&cand));
    assert_eq!(p140.cursor, 8192);
    assert_eq!(p140.prefill_work, 140);
    assert_eq!(p140.anchor(1), p140.cursor);
    assert_eq!(p140.anchor(1), 8192);
    assert_eq!(p140.groups[1].len(), 128);
    assert_eq!(p140.groups[2].len(), 128);

    // 3. 141-token suffix -> 141 Early + 140 Late/seed rows (`late_from == P - 140`, `drop_late_draft == true`).
    let p141 = plan_restore(&policy, 8192 + 141, 8192, &[], &[cand]);
    assert_eq!(p141.cursor, 8192);
    assert_eq!(p141.prefill_work, 141);
    assert!(p141.anchor(1) > p141.cursor);
    assert_eq!(p141.anchor(1), 8193);
    assert_eq!(p141.prompt_len - p141.anchor(1), 140);
    assert_eq!(p141.groups[0].len(), 128);
    assert!(p141.groups[1].is_empty());
    assert!(p141.groups[2].is_empty());
}

#[test]
fn hybrid_spills_to_host_pool_and_reads_the_demoted_frontier() {
    let caps = MockConfig {
        page_tokens: 16,
        has_boundary: false,
        has_handoff: true,
        reusable_frontier: true,
        support_spec: false,
        ..MockConfig::default()
    }
    .capabilities();
    let bytes = keel_engine::FrontierGroupGeometry::from_capabilities(&caps, 64)
        .unwrap()
        .aligned_group_bytes;
    let m = run_two_turn_cluster_frontier_case(
        "hybrid-spill",
        ClusterTopology::Hybrid,
        0,
        bytes,
        8 * bytes,
        false,
        false,
    );
    assert!(m.directory.moves_committed > 0, "{m:?}");
    assert!(
        m.exact_frontier_hits_host_pool + m.clipped_frontier_hits_host_pool > 0,
        "{m:?}"
    );
    assert!(m.partial_page_hits_private_tail > 0, "{m:?}");
}

#[test]
fn optional_frontier_save_backpressure_never_starves_mandatory_pd() {
    // 1. Direct Router/Directory verification: when all frontier groups are pinned/full,
    //    ReserveFrontier returns Skipped(CapacityExhausted) and increments skip counter without error.
    let mock_cfg = MockConfig {
        model_id: "deepseek-v41-bp".into(),
        page_tokens: 16,
        vocab_size: SYNTH_VOCAB_SIZE,
        max_seqs: 4,
        max_batch_tokens: 256,
        has_boundary: false,
        has_handoff: true,
        reusable_frontier: true,
        extra_features: vec![FEATURE_DEEPSEEK_V41_FRONTIER_RESTORE.into()],
        ..MockConfig::default()
    };
    let caps = fixture_caps(&mock_cfg);
    let domain = Domain::of(&caps);
    let (fabric, _) =
        keel_node::connect::build_fabric(None, "deepseek-v41-bp", None, false, &[], false).unwrap();
    let layouts = Arc::new(Layouts::default());
    let cache = Arc::new(LocalCache::new(domain));
    let geom = keel_engine::FrontierGroupGeometry::from_capabilities(&caps, 64).unwrap();
    let one_group_bytes = geom.aligned_group_bytes;
    let arena = HostFrontierArena::alloc(
        &fabric,
        cache.as_ref(),
        &layouts,
        &caps,
        &HostFrontierConfig {
            budget_bytes: one_group_bytes,
            opts: HostOpts::default(),
            align: 64,
        },
    )
    .expect("alloc 1-group frontier arena");
    assert_eq!(arena.capacity().groups, 1);
    cache
        .register_frontier_pool(&arena, FrontierRouteTier::HostLocal, FrontierNodeId(0))
        .unwrap();
    // Occupy the lone slot with an active reservation (cannot be evicted while writing).
    let req = ReserveFrontierReq {
        point: FrontierPoint::Prompt,
        scope: 1,
        format: 1,
        tp_layout: keel_scheduling::kv::frontier_tp_layout(&caps),
        position: 32,
        epoch: 1,
        preferred_tier: FrontierRouteTier::HostLocal,
        preferred_node: Some(FrontierNodeId(0)),
        allow_host_pool_fallback: true,
    };
    let first = cache.reserve_frontier(req).unwrap();
    assert!(matches!(first, ReserveFrontierOutcome::Reserved(_)));
    // Second concurrent save hits backpressure -> Skipped(CapacityExhausted), NEVER blocks or errors!
    let second = cache
        .reserve_frontier(ReserveFrontierReq {
            position: 48,
            epoch: 2,
            ..req
        })
        .unwrap();
    assert_eq!(
        second,
        ReserveFrontierOutcome::Skipped(keel_pages::SkipReason::CapacityExhausted)
    );
    assert_eq!(cache.frontier_metrics().skipped_saves_capacity_exhausted, 1);

    // 2. Full Direct P/D HTTP cluster with host frontier retention disabled (0 bytes):
    //    mandatory P/D handoff and response succeed cleanly with zero starvation.
    let m = run_two_turn_cluster_frontier_case(
        "pd-disabled-no-starve",
        ClusterTopology::DirectPd,
        0,
        0,
        0,
        true,
        false,
    );
    assert_eq!(m.allocated_frontier_bytes_host_local, 0);
    assert_eq!(m.allocated_frontier_bytes_host_pool, 0);
}

#[test]
fn optional_frontier_load_failure_fences_replans_and_never_reports_projected_hit() {
    let mock_cfg = MockConfig {
        model_id: "deepseek-v41-opt-fail".into(),
        page_tokens: 16,
        vocab_size: SYNTH_VOCAB_SIZE,
        sample_vocab: Some(94),
        max_seqs: 4,
        max_batch_tokens: 256,
        has_boundary: false,
        has_handoff: true,
        reusable_frontier: true,
        extra_features: vec![FEATURE_DEEPSEEK_V41_FRONTIER_RESTORE.into()],
        ..MockConfig::default()
    };
    let caps = fixture_caps(&mock_cfg);
    let domain = Domain::of(&caps);
    let (fabric, _) =
        keel_node::connect::build_fabric(None, "deepseek-v41-opt-fail", None, false, &[], false)
            .unwrap();
    let layouts = Arc::new(Layouts::default());
    let cache = Arc::new(LocalCache::new(domain));
    let mut spec = build_mock_frontier_replica(
        mock_cfg,
        &fabric,
        &layouts,
        cache,
        ReplicaRole::Hybrid,
        "opt0",
        32,
        false,
    );
    let ws_regions = spec.replica.kv_pool().workspace().regions.clone();
    let mut router = Router::new(QosPolicy::default(), RouterConfig::default());
    let reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "n0".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "loopback:opt-fail".into(),
                host_mem_bytes: 1 << 30,
                preprocess: None,
                host_pools: Vec::new(),
                frontier_pools: Vec::new(),
                replicas: Vec::new(),
                node_id: None,
                incarnation: IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let _ = reg;

    // Admit with a bogus unregistered source region in `optional_frontier_loads` so planning fails:
    // Replica MUST NOT fail admission — it must replan cleanly from surviving full pages (`K = R = 16`),
    // emit `Notice::FrontierReadDone { ok: false, payload_bytes: 0 }`, and finish generation cleanly!
    struct Sink(Arc<parking_lot::Mutex<Vec<u32>>>);
    impl Output for Sink {
        fn append(&self, _: u32, tokens: &[u32]) -> bool {
            self.0.lock().extend_from_slice(tokens);
            true
        }
        fn finish(&self, _: u32, _: keel_render::FinishReason) -> bool {
            true
        }
    }
    let out = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let policy = fixture_policy(16, false);
    let projected = plan_restore(
        &policy,
        36,
        16,
        &[],
        &[FrontierCandidate {
            generation: 7,
            source_position: 24,
            common_prefix_end: 24,
            anchor_incarnation_matches: true,
            fragment: Some(keel_scheduling::kv::TailCopyDescriptor {
                source: TailCopySource::FrontierPrivateTail {
                    frontier_generation: 7,
                    source_tail_tokens: 8,
                },
                page_index: 1,
                valid_tokens: 8,
            }),
            saved_groups: GroupRanges::from([
                GroupRange::new(0, 24),
                GroupRange::new(0, 24),
                GroupRange::empty_at(24),
            ]),
            residual_mask_at_f: 0,
            residual_complete_at_f: false,
            transfer_cost: 0,
        }],
    );
    assert_eq!(projected.cursor, 24);

    let admit = ExternalAdmit {
        lease: keel_engine::LeaseId(99),
        matched_pages: 1,
        page_tables: vec![(
            KindId(0),
            vec![
                SlotRef {
                    region: ws_regions[0],
                    index: 0,
                    span: None,
                },
                SlotRef {
                    region: ws_regions[0],
                    index: 1,
                    span: None,
                },
                SlotRef {
                    region: ws_regions[0],
                    index: 2,
                    span: None,
                },
            ],
        )],
        boundary_slots: Vec::new(),
        private_slots: vec![(
            KindId(1),
            SlotRef {
                region: ws_regions[1],
                index: 0,
                span: None,
            },
        )],
        loads: Vec::new(),
        handoff_loads: Vec::new(),
        load_ticket: None,
        shared_tickets: Vec::new(),
        first_token: None,
        first_token_logprob: None,
        snapshots: None,
        restore_pos: Some(24),
        restore_plan: Some(projected),
    };
    let bogus_optional_copy = LogicalCopy {
        kind: KindId(1),
        anchor: LogicalAnchor::State { position: 24 },
        src: SlotRef {
            region: keel_engine::RegionId(999_999),
            index: 0,
            span: None,
        },
        dst: SlotRef {
            region: ws_regions[1],
            index: 0,
            span: None,
        },
    };
    spec.replica
        .submit_admitted_with_frontier(
            Request {
                id: 501,
                tokens: (1..=36).collect(),
                media: Vec::new(),
                tenant: Vec::new(),
                sampling: SamplingParams::default(),
                max_new_tokens: 4,
                priority: 0,
                top_logprobs: None,
                output: Arc::new(Sink(out.clone())),
                extra: Vec::new(),
            },
            false,
            admit,
            vec![bogus_optional_copy],
            false,
        )
        .expect("optional frontier load failure must NOT fail request admission");

    let mut read_failed_notice = false;
    let mut completed = false;
    for _ in 0..200 {
        spec.replica.poll();
        for n in spec.replica.take_notices() {
            match n {
                Notice::FrontierReadDone {
                    req_id: 501,
                    ok: false,
                    payload_bytes: 0,
                    ..
                } => read_failed_notice = true,
                Notice::Finished { id: 501, .. } => completed = true,
                _ => {}
            }
        }
        if completed {
            break;
        }
        thread::sleep(Duration::from_millis(2));
    }
    assert!(
        read_failed_notice,
        "must emit FrontierReadDone(ok=false, payload_bytes=0) on optional frontier failure"
    );
    assert!(
        completed,
        "request must complete cleanly after replanning from R"
    );
    assert_eq!(out.lock().len(), 4);
}

#[test]
fn cascading_anchor_eviction_invalidates_host_frontiers_and_rejects_storage_gpu() {
    let mock_cfg = MockConfig {
        model_id: "deepseek-v41-cascade".into(),
        page_tokens: 16,
        vocab_size: SYNTH_VOCAB_SIZE,
        max_seqs: 4,
        max_batch_tokens: 256,
        has_boundary: false,
        has_handoff: true,
        reusable_frontier: true,
        extra_features: vec![FEATURE_DEEPSEEK_V41_FRONTIER_RESTORE.into()],
        ..MockConfig::default()
    };
    let caps = fixture_caps(&mock_cfg);
    let domain = Domain::of(&caps);
    let (fabric, _) =
        keel_node::connect::build_fabric(None, "deepseek-v41-cascade", None, false, &[], false)
            .unwrap();
    let layouts = Arc::new(Layouts::default());
    let cache = Arc::new(LocalCache::new(domain.clone()));

    // 1. PoolBuilder rejects GpuWorkspace and Storage tiers for frontier arenas.
    let pb = PoolBuilder {
        fabric: &fabric,
        cache: cache.as_ref(),
        layouts: &layouts,
        caps: &caps,
    };
    assert!(
        pb.frontier_tier_for(CacheTier::GpuWorkspace, 4 << 20, false, 64)
            .is_err()
    );
    assert!(
        pb.frontier_tier_for(CacheTier::Storage { priority: 0 }, 4 << 20, false, 64)
            .is_err()
    );

    // 2. Register 1-page workspace and host frontier arena, seal page k0, commit frontier anchored on k0.
    let ws = cache
        .add_workspace(&keel_engine::WorkspaceSpec {
            kinds: vec![1, 2],
            next: None,
        })
        .unwrap();
    let arena = HostFrontierArena::alloc(
        &fabric,
        cache.as_ref(),
        &layouts,
        &caps,
        &HostFrontierConfig {
            budget_bytes: 4 << 20,
            opts: HostOpts::default(),
            align: 64,
        },
    )
    .unwrap();
    cache
        .register_frontier_pool(&arena, FrontierRouteTier::HostLocal, FrontierNodeId(0))
        .unwrap();

    let salt = KeySalt::new(&domain, b"t");
    let toks_a: Vec<u32> = (1..=20).collect();
    let mut keys_a = Vec::new();
    page_keys(&salt, &toks_a, &[], &mut keys_a);
    let a1 = cache
        .admit(&keel_engine::AdmitReq {
            checkpoint: None,
            workspace: ws.pool,
            keys: &keys_a,
            use_pages: keel_engine::Use::Best { max: 1 },
            need: &[],
            new_pages: keel_engine::PageGrant::Total(1),
            private: &[(KindId(1), 1)],
            snapshots: None,
            accounted: 0,
        })
        .unwrap();
    let prog = cache.seal_range(a1.lease, 0, None, None, &[(keys_a[0], &[])], true);
    assert_eq!(prog.depth, 1);
    let res = match cache
        .reserve_frontier(ReserveFrontierReq {
            point: FrontierPoint::Prompt,
            scope: 1,
            format: 1,
            tp_layout: keel_scheduling::kv::frontier_tp_layout(&caps),
            position: 16,
            epoch: 1,
            preferred_tier: FrontierRouteTier::HostLocal,
            preferred_node: Some(FrontierNodeId(0)),
            allow_host_pool_fallback: true,
        })
        .unwrap()
    {
        ReserveFrontierOutcome::Reserved(r) => r,
        other => panic!("expected Reserved, got {other:?}"),
    };
    cache.mark_frontier_writing(res).unwrap();
    let (primary_anchor, anchors_vec, witnesses) =
        keel_scheduling::kv::build_frontier_anchors_and_witnesses(
            |k| (k == keys_a[0]).then_some(prog.incarnation),
            1,
            1,
            16,
            128,
            &toks_a,
            &keys_a,
            &[],
            16,
        )
        .expect("build frontier anchors & witnesses");
    let commit = FrontierCommit {
        position: 16,
        page_tokens: 16,
        tail_len: 0,
        primary_anchor,
        indexed_anchors: anchors_vec.into_iter().collect(),
        intervals: GroupIntervals::from([ValidInterval::new(0, 16); 3]),
        residual: ResidualValidity {
            valid_mask: 0,
            complete_at_cut: false,
        },
        witnesses,
        expected_ranks: 1,
        completed_ranks: 1,
        component_receipts_complete: true,
        writer_fenced: true,
        payload_bytes: 128,
    };
    cache
        .commit_frontier(Some(a1.lease), res, commit)
        .expect("commit frontier anchored on k0");
    assert!(cache.frontier_record(res.group).is_some());
    let _ = cache.release(a1.lease);

    // 3. Evict the last copy of k0 by admitting an unrelated page into the 1-slot workspace ->
    //    cascading invalidation MUST invalidate the dependent host frontier!
    let toks_b: Vec<u32> = (100..=120).collect();
    let mut keys_b = Vec::new();
    page_keys(&salt, &toks_b, &[], &mut keys_b);
    assert_ne!(keys_b[0], keys_a[0]);
    let a2 = cache
        .admit(&keel_engine::AdmitReq {
            checkpoint: None,
            workspace: ws.pool,
            keys: &keys_b,
            use_pages: keel_engine::Use::Best { max: 1 },
            need: &[],
            new_pages: keel_engine::PageGrant::Total(1),
            private: &[],
            snapshots: None,
            accounted: 0,
        })
        .unwrap();
    assert!(
        cache.frontier_record(res.group).is_none(),
        "evicting the last copy of k0 MUST cascade-invalidate dependent host frontier"
    );
    let _ = cache.release(a2.lease);

    // 4. Clean rollback toggle: disabling frontier admissions rejects new reservations cleanly.
    cache.set_frontier_admissions_enabled(false);
    let skipped = cache
        .reserve_frontier(ReserveFrontierReq {
            point: FrontierPoint::Prompt,
            scope: 1,
            format: 1,
            tp_layout: keel_scheduling::kv::frontier_tp_layout(&caps),
            position: 16,
            epoch: 2,
            preferred_tier: FrontierRouteTier::HostLocal,
            preferred_node: Some(FrontierNodeId(0)),
            allow_host_pool_fallback: true,
        })
        .unwrap();
    assert_eq!(
        skipped,
        ReserveFrontierOutcome::Skipped(keel_pages::SkipReason::NoPoolAvailable)
    );
    let _ = TransferPlan::default();
}

#[test]
fn deepseek_v41_config_frontier_budget_validation_and_colocated_merge() {
    assert_eq!(DEEPSEEK_V41_FLASH_FRONTIER_GROUP_BYTES_PER_RANK, 2_975_680);
    assert_eq!(deepseek_v41_flash_frontier_group_bytes(4), 11_902_720);

    // 1. Default config disables host frontier retention on both tiers and preserves handoff_slots separately.
    let def = MasterConfig::from_toml_str("").expect("default config parses");
    assert_eq!(def.roles.prefill, None);
    let tpl_def = keel_models::deepseek_v41::config::RoleTemplateConfig::default();
    assert_eq!(tpl_def.host_local_frontier_bytes, None);
    assert_eq!(tpl_def.host_pool_frontier_bytes, None);
    assert_eq!(tpl_def.handoff_slots, 16);

    // 2. Nonzero frontier limit below one TP4 group (11,902,720 B) is rejected for non-mock DEEPSEEK_V41.
    let sub_group_toml = r#"
[roles.prefill]
parallelism = { tp = 4 }
max_seqs = 32
handoff_slots = 32
host_local_frontier_bytes = "10MiB"
"#;
    let err = MasterConfig::from_toml_str(sub_group_toml).unwrap_err();
    assert!(
        err.contains("host_local_frontier_bytes") && err.contains("11902720"),
        "expected sub-group rejection error, got: {err}"
    );

    // 3. Valid nonzero frontier budgets on colocated roles (`Both`) max-merge per tier and keep handoff_slots separate.
    let valid_toml = r#"
[model]
mock = false

[roles.prefill]
parallelism = { tp = 4 }
replicas_per_node = 1
max_seqs = 64
handoff_slots = 64
host_local_frontier_bytes = "64MiB"
host_pool_frontier_bytes = "128MiB"

[roles.decode]
parallelism = { tp = 4 }
replicas_per_node = 1
max_seqs = 128
handoff_slots = 6
host_local_frontier_bytes = "256MiB"
host_pool_frontier_bytes = "64MiB"
"#;
    let cfg = MasterConfig::from_toml_str(valid_toml).expect("valid DEEPSEEK_V41 frontier config");
    let mut assigner = DeepSeekV41NodeAssigner::from_master_config(&cfg);
    let mut inv = HardwareInventory::default();
    for i in 0..8u32 {
        inv.gpus.push(keel_router::GpuInfo {
            ordinal: i,
            device_id: i.to_string(),
            name: "example-gpu".into(),
            vram_bytes: 140 << 30,
        });
    }
    let node = NodeState {
        id: NodeId(1),
        name: "colocated-node".into(),
        proc_name: "node-1".into(),
        control_addr: None,
        peer: None,
        control_ep: "node".into(),
        link_addr: None,
        transport_peer_addr: "127.0.0.1:9000".into(),
        host_mem_bytes: 512 << 30,
        incarnation: IncarnationId(1),
        lifecycle: NodeLifecycle::Stopped,
        role_hint: Some("both".into()),
        labels: Default::default(),
        inventory: Some(inv),
        assignment: None,
        assignment_generation: 0,
        last_heartbeat: Instant::now(),
        replica_ids: Vec::new(),
        host_pool_ids: Vec::new(),
        region_ids: Vec::new(),
        healthy: false,
    };
    let cluster = ClusterState::new();
    let assign = assigner
        .plan_node_assignment(&node, &cluster)
        .expect("colocated assignment");
    assert_eq!(
        assign.host_local_frontier_bytes,
        ByteSize::parse("256MiB").unwrap().as_u64()
    );
    assert_eq!(
        assign.host_pool_frontier_bytes,
        ByteSize::parse("128MiB").unwrap().as_u64()
    );
    assert_eq!(assign.replicas.len(), 2);
    let p_extra: keel_models::deepseek_v41::config::DeepSeekV41AssignedReplicaExtra =
        serde_json::from_str(&assign.replicas[0].extra_config_json).unwrap();
    let d_extra: keel_models::deepseek_v41::config::DeepSeekV41AssignedReplicaExtra =
        serde_json::from_str(&assign.replicas[1].extra_config_json).unwrap();
    assert_eq!(p_extra.handoff_slots, 64);
    assert_eq!(d_extra.handoff_slots, 6);
    assert_eq!(p_extra.max_seqs, 64);
    assert_eq!(d_extra.max_seqs, 128);
}

#[test]
fn short_remote_parents_support_publication_independently_of_frontier_restores() {
    use keel_models::deepseek_v41::config::MasterConfig;
    use keel_router::policy::defaults::{
        BaselineDecodePolicy, BaselinePrefillPolicy, LeadStepHandoffPolicy, LeastLoadedPreprocess,
        LocalityCachePolicy,
    };
    use keel_router::wire::{
        FrontierPoolRegistration, HostPoolRegistration, ManagedRegistration, RegisterNodeReq,
        ReplicaRegistration,
    };
    use keel_router::{
        CacheDomain, CacheTier, CompositePolicy, IngressReturn, PreprocessedJob, ReplicaRole,
        ReqId, Router, RouterAction, RouterConfig, StorageScope, TierId,
    };
    use keel_scheduling::kv::{
        ResumeInput, build_frontier_anchors_and_witnesses, frontier_tp_layout,
    };
    use keel_scheduling::prefix::{KeySalt, page_keys};

    // 1. Verify TOML defaults & overrides for independent `min_frontier_branch_tokens`.
    let default_cfg = MasterConfig::from_toml_str("").expect("default master toml");
    assert_eq!(default_cfg.router.min_gather_tokens, 512);
    assert_eq!(default_cfg.router.min_frontier_branch_tokens, 512);
    assert_eq!(RouterConfig::default().min_frontier_branch_tokens, 512);

    let custom_cfg = MasterConfig::from_toml_str(
        r#"
[router]
min_gather_tokens = 0
min_frontier_branch_tokens = 768
"#,
    )
    .expect("custom master toml");
    assert_eq!(custom_cfg.router.min_gather_tokens, 0);
    assert_eq!(custom_cfg.router.min_frontier_branch_tokens, 768);
    let rc = custom_cfg.router.to_router_config(&custom_cfg.management);
    assert_eq!(rc.min_gather_tokens, 0);
    assert_eq!(rc.min_frontier_branch_tokens, 768);

    // Helper: build a 1P + 1D cluster with B=64 DeepSeek-V4.1 frontier capabilities,
    // seal a sequence on D (so P has local_l1 == 0 and remote usable pages on D),
    // and publish a HostLocal frontier at `frontier_pos` on D.
    let page_tokens = 64u32;
    let pt = page_tokens as usize;
    let mock_cfg = MockConfig {
        model_id: "deepseek-v41-thresh".into(),
        page_tokens,
        vocab_size: 32_000,
        max_seqs: 8,
        max_batch_tokens: 4096,
        max_queue_depth: 4,
        has_boundary: false,
        has_handoff: true,
        reusable_frontier: true,
        support_spec: false,
        extra_features: vec![FEATURE_DEEPSEEK_V41_FRONTIER_RESTORE.into()],
        ..MockConfig::default()
    };
    let caps = fixture_caps(&mock_cfg);
    let domain = CacheDomain::from_capabilities(&caps);
    let salt = KeySalt::new(&domain, b"tenant-t");

    let all_kinds: Vec<KindId> = (0..caps.kv_kinds.len() as u16).map(KindId).collect();

    let setup_cluster = |min_gather: u32, min_frontier: u32| {
        let policy = CompositePolicy {
            preprocess: LeastLoadedPreprocess::default(),
            prefill: BaselinePrefillPolicy::default(),
            decode: BaselineDecodePolicy::default(),
            cache: LocalityCachePolicy::default(),
            handoff_lead: LeadStepHandoffPolicy::post_prefill(),
        };
        let mut router = Router::new(
            policy,
            RouterConfig {
                min_gather_tokens: min_gather,
                min_frontier_branch_tokens: min_frontier,
                ..RouterConfig::default()
            },
        );
        let p_reg = router
            .register_node(
                RegisterNodeReq {
                    proc_name: "p-node".into(),
                    control_ep: "node-p".into(),
                    link_addr: None,
                    transport_peer_addr: "192.0.2.1:9000".into(),
                    host_mem_bytes: 64 << 30,
                    preprocess: None,
                    host_pools: Vec::<HostPoolRegistration>::new(),
                    frontier_pools: Vec::new(),
                    replicas: vec![ReplicaRegistration::Managed(ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        ep_name: "p0".into(),
                        role: ReplicaRole::Prefill,
                        tier: None,
                        capabilities: caps.clone(),
                        slots_per_kind: vec![8192, 8],
                        exports: Vec::new(),
                    })],
                    node_id: None,
                    incarnation: keel_router::IncarnationId(1),
                    assignment_generation: 0,
                },
                None,
                None,
            )
            .expect("register P");
        let d_reg = router
            .register_node(
                RegisterNodeReq {
                    proc_name: "d-node".into(),
                    control_ep: "node-d".into(),
                    link_addr: None,
                    transport_peer_addr: "192.0.2.2:9000".into(),
                    host_mem_bytes: 64 << 30,
                    preprocess: None,
                    host_pools: Vec::new(),
                    frontier_pools: vec![FrontierPoolRegistration {
                        tier: CacheTier::HostLocal,
                        domain: domain.clone(),
                        groups: 8,
                        group_bytes: 16 << 20,
                        actual_bytes: 128 << 20,
                        requested_bytes: 128 << 20,
                        kinds: all_kinds.clone(),
                        exports: Vec::new(),
                        scope: StorageScope::Local,
                    }],
                    replicas: vec![ReplicaRegistration::Managed(ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        ep_name: "d0".into(),
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("default")),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![8192, 8],
                        exports: Vec::new(),
                    })],
                    node_id: None,
                    incarnation: keel_router::IncarnationId(1),
                    assignment_generation: 0,
                },
                None,
                None,
            )
            .expect("register D");
        (router, p_reg, d_reg)
    };

    let compute_keys = |tokens: &[u32]| -> Vec<keel_router::PageKey> {
        let mut out = Vec::new();
        page_keys(&salt, tokens, &[], &mut out);
        out
    };

    let seed_remote_prefix_and_frontier =
        |router: &mut Router<_>,
         d_node: keel_router::NodeId,
         d_pool: keel_router::PoolId,
         tokens: &[u32],
         frontier_pos: u64,
         seal_pages: usize| {
            let keys = compute_keys(tokens);
            let (cluster, cache) = router.cluster_and_cache_mut();
            let ad = cache
                .admit(
                    cluster,
                    &keel_router::cache::AdmitParams {
                        domain: &domain,
                        workspace: d_pool,
                        dst_node: d_node,
                        keys: &keys,
                        max_use_pages: 0,
                        need_boundary: &[],
                        total_pages: (seal_pages as u32) + 1,
                        private_slots: &[(KindId(1), 1)],
                        snapshots: None,
                        accounted_pages: 0,
                    },
                    |_, _| None,
                )
                .expect("seed admit on D");
            let pages: Vec<(keel_router::PageKey, Vec<keel_router::SlotRef>)> = keys[..seal_pages]
                .iter()
                .copied()
                .map(|k| (k, Vec::new()))
                .collect();
            let prog = router
                .cache_mut()
                .seal_range(ad.lease, 0, None, None, &pages, true);
            assert_eq!(prog.depth as usize, seal_pages);
            assert_eq!(prog.rejected_at, None);

            let resume = ResumeInput::new(&caps, b"tenant-t", tokens, &keys, &[]);
            let tp_layout = frontier_tp_layout(&caps);
            let (outcome, _) = router
                .cache_mut()
                .reserve_frontier(
                    &domain,
                    keel_pages::ReserveFrontierReq {
                        point: keel_pages::FrontierPoint::Output,
                        scope: resume.scope,
                        format: resume.format,
                        tp_layout,
                        position: frontier_pos,
                        epoch: 0,
                        preferred_tier: keel_pages::FrontierRouteTier::HostLocal,
                        preferred_node: Some(keel_pages::FrontierNodeId(d_node.0)),
                        allow_host_pool_fallback: true,
                    },
                )
                .expect("reserve seed frontier");
            let reservation = match outcome {
                keel_pages::ReserveFrontierOutcome::Reserved(r) => r,
                other => panic!("expected Reserved frontier, got {other:?}"),
            };
            let (primary_anchor, anchors, witnesses) = build_frontier_anchors_and_witnesses(
                |k| router.cache().page_incarnation(&domain, k),
                resume.scope,
                resume.format,
                page_tokens,
                128,
                tokens,
                &keys,
                &[],
                frontier_pos,
            )
            .expect("build anchors & witnesses");
            let tail_len = (frontier_pos % u64::from(page_tokens)) as u32;
            let interval =
                keel_pages::ValidInterval::new(frontier_pos.saturating_sub(128), frontier_pos);
            let commit = keel_pages::FrontierCommit {
                position: frontier_pos,
                page_tokens,
                tail_len,
                primary_anchor,
                indexed_anchors: anchors.into_iter().collect(),
                intervals: keel_pages::GroupIntervals::from([interval; 3]),
                residual: keel_pages::ResidualValidity {
                    valid_mask: if frontier_pos % 2 == 1 { 0x7 } else { 0 },
                    complete_at_cut: frontier_pos % 2 == 1,
                },
                witnesses,
                expected_ranks: 1,
                completed_ranks: 1,
                component_receipts_complete: true,
                writer_fenced: true,
                payload_bytes: 1024,
            };
            router
                .cache_mut()
                .commit_frontier(
                    &domain,
                    Some(ad.lease),
                    reservation,
                    commit,
                    (frontier_pos / u64::from(page_tokens)) as u32,
                )
                .expect("commit seed frontier");
            router
                .cache_mut()
                .release(ad.lease)
                .expect("release seed lease");
            keys
        };

    let make_job = |req_id: u64, tokens: Vec<u32>| PreprocessedJob {
        trace_id: 0,
        tokenizer_id: None,
        cache_domain: Some(domain.clone()),
        req_id: ReqId(req_id),
        model_id: "deepseek-v41-thresh".into(),
        tier: TierId::new("default"),
        priority: 0,
        tenant: b"tenant-t".to_vec(),
        billing: Default::default(),
        usage_keys: Vec::new(),
        usage_seed: None,
        shared_page_keys: false,
        page_keys: compute_keys(&tokens),
        tokens,
        media_spans: Vec::new(),
        media_blobs: Vec::new(),
        sampling: keel_engine_protocol::SamplingParams::default(),
        max_new_tokens: 16,
        stop_strings: Vec::new(),
        stream: true,
        include_usage: true,
        logprobs: None,
        envelope: keel_protocol::Envelope {
            surface: keel_protocol::Surface::Chat,
            anthropic_version: None,
            anthropic_beta: None,
            include: None,
            reasoning_summary: None,
            reasoning_exclude: None,
            thinking_display: None,
            context_window_capped: false,
        },
        engine_extra: Default::default(),
        output_init: Vec::new(),
        policy_meta: Vec::new(),
        ingress: IngressReturn {
            proc_name: "gw".into(),
            ep_id: 1,
            link_addr: None,
        },
    };

    // Case A: min_gather_tokens = 0, min_frontier_branch_tokens = 512 (INDEPENDENT!).
    // Blocks < 512 (both 2-token Root SealedPageClone and 250-token Turn 2), allows >= 512 (539 tail & 534 sealed fork).
    {
        let (mut router, _p_reg, d_reg) = setup_cluster(0, 512);
        let d_pool = match d_reg.replicas[0].resources {
            keel_router::wire::RegisteredResources::Managed(ref w) => w.workspace_pool,
            _ => unreachable!(),
        };
        // Seed a 250-token Turn 1 (3 full pages = 192 + 58 tail) with shared 2-token chat header [1, 2, ...].
        let mut turn1_short: Vec<u32> = (1..=250).collect();
        turn1_short[0] = 1;
        turn1_short[1] = 2;
        seed_remote_prefix_and_frontier(&mut router, d_reg.node_id, d_pool, &turn1_short, 250, 3);

        // A1: Fresh unrelated prompt sharing ONLY 2-token chat header [1, 2] at R == 0 -> MUST NOT branch!
        let mut fresh_prompt: Vec<u32> = (1000..1128).collect();
        fresh_prompt[0] = 1;
        fresh_prompt[1] = 2;
        assert!(router.submit_job(make_job(10, fresh_prompt)).accepted);
        router.step();
        let cmd_fresh = router
            .take_actions()
            .into_iter()
            .find_map(|a| match a {
                RouterAction::RunPrefill { cmd, .. } => Some(cmd),
                _ => None,
            })
            .expect("fresh RunPrefill");
        assert_eq!(cmd_fresh.matched_pages, 0);
        assert!(
            cmd_fresh.optional_frontier_loads.is_empty(),
            "2-token Root match must be blocked by min_frontier_branch_tokens=512"
        );
        assert_eq!(cmd_fresh.restore_pos, None);

        // A2: Short Turn 2 (250 + 20 = 270 tokens): min_gather=0 gathers 3 full pages (192 tokens),
        // but frontier at F=250 < 512 is blocked cleanly!
        let mut turn2_short = turn1_short.clone();
        turn2_short.extend(2000..2020);
        assert!(router.submit_job(make_job(11, turn2_short)).accepted);
        router.step();
        let cmd_short = router
            .take_actions()
            .into_iter()
            .find_map(|a| match a {
                RouterAction::RunPrefill { cmd, .. } => Some(cmd),
                _ => None,
            })
            .expect("short Turn 2 RunPrefill");
        assert_eq!(
            cmd_short.matched_pages, 3,
            "min_gather=0 still gathers 3 full pages"
        );
        assert!(
            cmd_short.optional_frontier_loads.is_empty(),
            "F=250 < 512 must block host frontier even when min_gather_tokens=0"
        );
        assert_eq!(
            router.frontier_metrics().skipped_saves_canonical_conflict,
            0
        );

        // A3: Long Turn 1 (539 tokens: 8 full pages = 512 + 27 tail) -> Turn 2 (555 tokens) hits frontier at C=539 >= 512!
        let long_turn1: Vec<u32> = (5000..5539).collect();
        seed_remote_prefix_and_frontier(&mut router, d_reg.node_id, d_pool, &long_turn1, 539, 8);
        let mut long_turn2 = long_turn1.clone();
        long_turn2.extend(6000..6016);
        assert!(router.submit_job(make_job(12, long_turn2)).accepted);
        router.step();
        let cmd_long = router
            .take_actions()
            .into_iter()
            .find_map(|a| match a {
                RouterAction::RunPrefill { cmd, .. } => Some(cmd),
                _ => None,
            })
            .expect("long Turn 2 RunPrefill");
        assert_eq!(cmd_long.matched_pages, 8);
        assert_eq!(cmd_long.restore_pos, Some(539));
        assert!(
            !cmd_long.optional_frontier_loads.is_empty(),
            "F=539 >= 512 must restore host frontier & private tail"
        );

        // A4: Sealed-page fork inside page 8 at 512 + 22 = 534 >= 512!
        let long_branch_a: Vec<u32> = (7000..7580).collect(); // 9 full pages (576) + 4 tail
        seed_remote_prefix_and_frontier(&mut router, d_reg.node_id, d_pool, &long_branch_a, 580, 9);
        let mut long_branch_b = long_branch_a[..534].to_vec();
        long_branch_b.extend(8000..8050);
        assert!(router.submit_job(make_job(13, long_branch_b)).accepted);
        router.step();
        let cmd_fork = router
            .take_actions()
            .into_iter()
            .find_map(|a| match a {
                RouterAction::RunPrefill { cmd, .. } => Some(cmd),
                _ => None,
            })
            .expect("long sealed fork RunPrefill");
        assert_eq!(cmd_fork.matched_pages, 8);
        assert_eq!(cmd_fork.restore_pos, Some(534));
        assert!(
            !cmd_fork.optional_frontier_loads.is_empty(),
            "SealedPageClone at C=534 >= 512 must restore cleanly"
        );
    }

    // A short common head on D must remain a valid parent of a new
    // prompt on P, including when the host snapshot is below the threshold.
    for min_frontier in [0, 512] {
        let (mut router, _p_reg, d_reg) = setup_cluster(512, min_frontier);
        let d_pool = d_reg.replicas[0].workspace().unwrap().workspace_pool;
        let seed: Vec<u32> = (1..=250).collect();
        seed_remote_prefix_and_frontier(&mut router, d_reg.node_id, d_pool, &seed, 250, 3);
        let mut branch = seed[..192].to_vec();
        branch.resize(145_064, 2000);
        let keys = compute_keys(&branch);
        assert!(router.submit_job(make_job(30, branch.clone())).accepted);
        router.step();
        let cmd = router
            .take_actions()
            .into_iter()
            .find_map(|a| match a {
                RouterAction::RunPrefill { cmd, .. } => Some(cmd),
                _ => None,
            })
            .unwrap();
        assert_eq!(cmd.matched_pages, 3);
        assert!(cmd.frontier_capture);
        if min_frontier == 512 {
            assert!(cmd.optional_frontier_loads.is_empty());
        }
        router.on_kv_loaded(keel_router::wire::KvLoadedMsg {
            req_id: ReqId(30),
            ticket: Some(cmd.load_ticket.unwrap()),
            handoff: None,
            ok: true,
            error: None,
        });
        let mut start = 3;
        let mut granted = cmd.page_tables[0].1.len();
        for batch in keys[3..].chunks(keel_router::wire::MAX_SEAL_RANGE_PAGES) {
            // A long prompt receives its workspace incrementally. A writer
            // must own every destination page before publishing a seal range.
            let end = start + batch.len();
            if end > granted {
                let growth = router.on_grow_lease(keel_router::wire::GrowLeaseReq {
                    req_id: ReqId(30),
                    lease: cmd.lease,
                    first_page: granted as u32,
                    additional_pages: (end - granted) as u32,
                });
                assert!(!growth.exhausted);
                assert_eq!(growth.granted[0].1.len(), end - granted);
                granted = end;
            }
            let parent = keys[start - 1];
            let ack = router
                .on_seal_range(keel_router::wire::SealRangeMsg {
                    req_id: ReqId(30),
                    lease: cmd.lease,
                    epoch: 1,
                    start_depth: start as u32,
                    predecessor: Some(parent),
                    predecessor_incarnation: router.cache().page_incarnation(&domain, parent),
                    pages: batch.iter().map(|&k| (k, vec![])).collect(),
                    confirmed_tokens: branch.len() as u64,
                    terminal: false,
                })
                .unwrap();
            start += batch.len();
            assert_eq!((ack.sealed_depth as usize, ack.rejected), (start, None));
        }
        router.cancel_job(ReqId(30));
        router.on_finish_lease(keel_router::wire::FinishLeaseMsg {
            req_id: ReqId(30),
            lease: cmd.lease,
            outputs: 0,
            output_keys: vec![],
            error: None,
            physical_depth: keys.len() as u32,
            confirmed_tokens: branch.len() as u64,
        });
        router.take_actions();
        assert_eq!(router.cache().lease_depth(cmd.lease), None);
        branch.resize(149_532, 3000);
        assert!(router.submit_job(make_job(32, branch)).accepted);
        router.step();
        let next = router
            .take_actions()
            .into_iter()
            .find_map(|a| match a {
                RouterAction::RunPrefill { cmd, .. } => Some(cmd),
                _ => None,
            })
            .unwrap();
        assert_eq!(next.matched_pages * page_tokens, 145_024);
        let long_turn1: Vec<u32> = (9000..9539).collect();
        seed_remote_prefix_and_frontier(&mut router, d_reg.node_id, d_pool, &long_turn1, 539, 8);
        let mut long_turn2 = long_turn1.clone();
        long_turn2.extend(9900..9920);
        assert!(router.submit_job(make_job(31, long_turn2)).accepted);
        router.step();
        let cmd_long = router
            .take_actions()
            .into_iter()
            .find_map(|a| match a {
                RouterAction::RunPrefill { cmd, .. } => Some(cmd),
                _ => None,
            })
            .expect("long prompt Turn 2");
        assert_eq!(cmd_long.matched_pages, 8);
        assert_eq!(cmd_long.restore_pos, Some(539));
        assert!(!cmd_long.optional_frontier_loads.is_empty());
    }

    // Case D: LocalCache::set_min_frontier_branch_tokens(512) blocks < 512 and allows >= 512.
    {
        let fabric =
            keel_node::connect::build_fabric(None, "local-thresh", None, false, &[], false)
                .expect("local fabric")
                .0;
        let layouts = Arc::new(Layouts::default());
        let local_cache = Arc::new(LocalCache::new(Domain::of(&caps)));
        local_cache.set_min_frontier_branch_tokens(512);
        assert_eq!(local_cache.min_frontier_branch_tokens(), 512);
        let ws = local_cache
            .add_workspace(&keel_engine::WorkspaceSpec {
                kinds: vec![64, 8],
                next: None,
            })
            .expect("local workspace");
        let arena = HostFrontierArena::alloc(
            &fabric,
            local_cache.as_ref(),
            &layouts,
            &caps,
            &HostFrontierConfig {
                budget_bytes: 64 << 20,
                opts: HostOpts::default(),
                align: 64,
            },
        )
        .expect("alloc local HostFrontierArena");
        local_cache
            .register_frontier_pool(&arena, FrontierRouteTier::HostLocal, FrontierNodeId(0))
            .expect("register local frontier pool");

        // Seed 250-token frontier (3 full pages + 58 tail).
        let short_toks: Vec<u32> = (1..=250).collect();
        let short_keys = compute_keys(&short_toks);
        let a1 = local_cache
            .admit(&keel_engine::AdmitReq {
                checkpoint: None,
                workspace: ws.pool,
                keys: &short_keys,
                use_pages: keel_engine::Use::Best { max: 0 },
                need: &[],
                new_pages: keel_engine::PageGrant::Total(4),
                private: &[(KindId(1), 1)],
                snapshots: None,
                accounted: 0,
            })
            .unwrap();
        local_cache.set_lease_prompt_full_pages(a1.lease, 3);
        let p_slice: Vec<(keel_pages::PageKey, &[keel_engine::SlotRef])> = short_keys[..3]
            .iter()
            .copied()
            .map(|k| (k, &[][..]))
            .collect();
        let _ = local_cache.seal_range(a1.lease, 0, None, None, &p_slice, true);
        // Pure prompt pages [0..3) MUST NOT increment generated_pages_sealed!
        assert_eq!(local_cache.frontier_metrics().generated_pages_sealed, 0);
        let (res, _, mut commit) = local_cache
            .reserve_local_frontier_capture(
                &caps,
                FrontierPoint::Output,
                1,
                250,
                3,
                58,
                &[(KindId(0), a1.tables[0][3])],
                &[(KindId(1), a1.private[0].1)],
                &short_keys,
                &short_toks,
                &[],
                b"tenant-t",
                GroupIntervals::from([ValidInterval::new(122, 250); 3]),
                ResidualValidity::default(),
            )
            .expect("reserve local short frontier");
        commit.writer_fenced = true;
        local_cache.finish_local_frontier_capture(a1.lease, res, Some(commit), 3, true);
        local_cache.release(a1.lease).unwrap();

        let mut short_t2 = short_toks.clone();
        short_t2.extend(300..310);
        let short_t2_keys = compute_keys(&short_t2);
        let a2 = local_cache
            .admit(&keel_engine::AdmitReq {
                checkpoint: None,
                workspace: ws.pool,
                keys: &short_t2_keys,
                use_pages: keel_engine::Use::Best { max: 3 },
                need: &[],
                new_pages: keel_engine::PageGrant::Total(5),
                private: &[(KindId(1), 1)],
                snapshots: None,
                accounted: 0,
            })
            .unwrap();
        assert!(
            local_cache
                .plan_and_pin_frontier_restore(
                    a2.lease,
                    &caps,
                    b"tenant-t",
                    &short_t2,
                    &short_t2_keys,
                    &[],
                    3,
                )
                .is_none(),
            "LocalCache with min_frontier_branch_tokens=512 must block F=250"
        );
        local_cache.release(a2.lease).unwrap();
    }
    let _ = pt;
}

#[allow(dead_code)]
fn _unused_path(_: &Path) {}
