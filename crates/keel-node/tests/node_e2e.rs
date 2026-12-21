use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use keel_engine::SessionDriver as EngineClient;
use keel_engine::{
    DefaultPolicy, Domain, HostPool, HostPoolConfig, KeySalt, KvPool, KvPoolSpec, Layouts,
    LocalCache, Replica, ReplicaConfig, page_keys,
};
use keel_engine_mock::{MockConfig, run_slave_conn};
use keel_engine_protocol::{ClientConfig, KindId, SamplingParams, SlaveListener};
use keel_link::{
    Addr, CallOpts, DialSpec, Endpoint, EndpointOpts, EpId, Flush, Incoming, Link, LinkAddr,
    LinkConfig, Prio, Retry, SendOpts, StreamRx,
};
use keel_multithread::{LaneConfig, Pool, PoolConfig};
use keel_node::{
    HostPoolAttachment, ManagedReplicaSpec, NodeControl, NodeMaster, NodeMasterConfig,
    StreamOutputFactory,
};
use keel_protocol::{Envelope, Surface};
use keel_render::{FinishReason, OutputError, OutputEvent, OutputParser, Usage};
use keel_router::policy::defaults::default_policy;
use keel_router::wire::{
    CANCEL_JOB, CancelJobMsg, DECODE_MEDIA, DecodeMediaReply, JOB_FAILED, RESPONSE_STREAM,
    SUBMIT_JOB,
};
use keel_router::{
    CacheDomain, CacheTier, EncodedChunk, IngressReturn, MediaBlobRef, MediaSpanInput, PageKey,
    PreprocessedJob, ReplicaRole, ReqId, ResponseHead, Router, RouterConfig, RouterEndpoint,
    RouterSource, TierId,
};
use keel_runtime::{LoopConfig, Runtime};
use keel_stream::{StreamConfig, StreamInit};
use keel_tokenize::{Detokenizer, TokenRole, Tokenizer};
use keel_transport::{Fabric, FabricConfig, HostOpts};
use serde_json::{Value, json};

static NEXT_UDS_ID: AtomicU64 = AtomicU64::new(1);

fn spawn_mock_engine_client(cfg: MockConfig) -> EngineClient {
    let id = NEXT_UDS_ID.fetch_add(1, Ordering::Relaxed);
    let path = PathBuf::from(format!(
        "/tmp/keel-node-test-{}-{id}.sock",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&path);
    let listener = SlaveListener::bind(&path).expect("bind mock UDS listener");
    let path_cleanup = path.clone();
    thread::spawn(move || {
        if let Ok(conn) = listener.accept() {
            let _ = run_slave_conn(cfg, conn);
        }
        let _ = std::fs::remove_file(&path_cleanup);
    });
    EngineClient::connect(&path, ClientConfig::default()).expect("connect mock engine client")
}

fn synthetic_detokenizer(vocab_size: u32) -> Detokenizer {
    let mut vocab = serde_json::Map::new();
    for id in 0..vocab_size {
        vocab.insert(format!("t{id} "), json!(id));
    }
    let spec = json!({
        "version": "1.0",
        "model": { "type": "WordLevel", "unk_token": "t0 ", "vocab": vocab },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": false,
            "use_regex": false
        }
    });
    let tok = Tokenizer::from_json(&spec.to_string()).expect("synthetic tokenizer");
    tok.detokenizer(|_| TokenRole::Text)
        .expect("synthetic detokenizer")
}

#[derive(Clone, Default)]
struct PlainTextParser {
    completion_tokens: usize,
}

impl OutputParser for PlainTextParser {
    fn push(
        &mut self,
        _token: u32,
        text: &str,
        events: &mut Vec<OutputEvent>,
    ) -> Result<(), OutputError> {
        self.completion_tokens += 1;
        if !text.is_empty() {
            events.push(OutputEvent::Content(text.to_owned()));
        }
        Ok(())
    }

    fn finish(
        &mut self,
        _reason: FinishReason,
        _events: &mut Vec<OutputEvent>,
    ) -> Result<(), OutputError> {
        Ok(())
    }

    fn snapshot(&self) -> Box<dyn OutputParser> {
        Box::new(self.clone())
    }

    fn holding(&self) -> bool {
        false
    }

    fn usage(&self) -> Usage {
        Usage {
            completion_tokens: self.completion_tokens,
            reasoning_tokens: 0,
        }
    }
}

struct DummyOutputFactory {
    detokenizer: Detokenizer,
}

impl DummyOutputFactory {
    fn new(vocab_size: u32) -> Self {
        Self {
            detokenizer: synthetic_detokenizer(vocab_size),
        }
    }
}

impl StreamOutputFactory for DummyOutputFactory {
    fn build_stream(
        &self,
        _model_id: &str,
        _output_init: &[u8],
        stop_strings: Vec<String>,
    ) -> Result<StreamInit, String> {
        Ok(StreamInit {
            parser: Box::new(PlainTextParser::default()),
            detokenizer: self.detokenizer.clone(),
            stop: stop_strings,
        })
    }
}

fn make_mt_pool() -> Pool {
    Pool::new(PoolConfig {
        threads: 2,
        lanes: vec![LaneConfig::new("stream")],
        ..PoolConfig::default()
    })
    .expect("create multithread pool")
}

fn make_job(
    req_id: u64,
    model_id: &str,
    tier: &str,
    domain: &Domain,
    tokens: Vec<u32>,
    max_new_tokens: u32,
    ingress: IngressReturn,
) -> PreprocessedJob {
    let tenant = b"test-tenant".to_vec();
    let salt = KeySalt::new(domain, &tenant);
    let mut keys = Vec::new();
    page_keys(&salt, &tokens, &[], &mut keys);
    PreprocessedJob {
        trace_id: 0,
        tokenizer_id: None,
        usage_keys: Vec::new(),
        usage_seed: None,
        shared_page_keys: false,
        cache_domain: None,
        req_id: ReqId(req_id),
        model_id: model_id.into(),
        tier: TierId::new(tier),
        priority: 0,
        tenant,
        billing: Default::default(),
        tokens,
        page_keys: keys.into_iter().map(|k| PageKey(k.0)).collect(),
        media_spans: Vec::new(),
        media_blobs: Vec::new(),
        sampling: SamplingParams {
            seed: 42 + req_id,
            ..SamplingParams::default()
        },
        max_new_tokens,
        stop_strings: Vec::new(),
        stream: true,
        include_usage: true,
        logprobs: None,
        envelope: Envelope {
            surface: Surface::Chat,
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
        ingress,
    }
}

struct BuiltReplica {
    spec: ManagedReplicaSpec,
    domain: Domain,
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
) -> BuiltReplica {
    build_client_replica(
        spawn_mock_engine_client(cfg),
        fabric,
        layouts,
        local_cache,
        every_page_slots,
        handoff_slots,
        role,
        tier,
        ep_name,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_client_replica(
    mut client: EngineClient,
    fabric: &Arc<Fabric>,
    layouts: &Arc<Layouts>,
    local_cache: &Arc<LocalCache>,
    every_page_slots: u32,
    handoff_slots: u32,
    role: ReplicaRole,
    tier: Option<TierId>,
    ep_name: &str,
) -> BuiltReplica {
    let caps = client.capabilities().clone();
    let domain = Domain::of(&caps);
    let segmented = keel_engine_protocol::elastic::binding(client.extensions(), "kv_extent_map")
        .is_some()
        && keel_engine_protocol::elastic::binding(client.extensions(), "profile_activation")
            .is_some();
    let boundary_slots = if caps
        .kv_kinds
        .iter()
        .any(|k| k.coverage == keel_engine_protocol::Coverage::Boundary)
    {
        every_page_slots
    } else {
        0
    };
    let kv_pool = KvPool::alloc_and_attach(
        fabric,
        local_cache.as_ref(),
        layouts,
        &mut client,
        &KvPoolSpec {
            elastic_base_slots: segmented.then_some(every_page_slots / 2),
            every_page_slots,
            boundary_slots,
            handoff_slots,
            align: 64,
            next_pool: None,
            ..KvPoolSpec::default()
        },
    )
    .expect("alloc and attach KvPool");

    let slots_per_kind = caps
        .kv_kinds
        .iter()
        .map(|k| match k.coverage {
            keel_engine_protocol::Coverage::EveryPage => every_page_slots,
            keel_engine_protocol::Coverage::Boundary => boundary_slots,
            keel_engine_protocol::Coverage::Handoff => handoff_slots,
        })
        .collect();

    let builder = Replica::builder(
        client,
        kv_pool,
        local_cache.clone(),
        fabric.clone(),
        layouts.clone(),
        Box::new(DefaultPolicy {
            lookahead: false,
            ..DefaultPolicy::default()
        }),
        ReplicaConfig {
            decode_pages: 2,
            grant_pages: 2,
            grow_watermark: 1,
            next_pool: None,
        },
    );
    let replica = if segmented || role == ReplicaRole::Prefill {
        builder.component(keel_engine::MediaComponent::new(1 << 20))
    } else {
        builder
    }
    .build()
    .expect("open Replica");

    BuiltReplica {
        spec: ManagedReplicaSpec {
            replica,
            role,
            tier,
            ep_name: ep_name.into(),
            slots_per_kind,
            role_rebuilder: None,
            cold_rebuilder: None,
        },
        domain,
    }
}

// Exercise the queued cut before activation by withholding D dispatch at the
// policy boundary while keeping a compatible, reservable destination.
struct HoldDecode;
impl keel_router::DecodePolicy for HoldDecode {
    fn schedule_decode(
        &mut self,
        _: &keel_router::DecodeJobView<'_>,
        _: &keel_router::DecodeTierView<'_>,
    ) -> keel_router::DecodeDecision {
        keel_router::DecodeDecision::Wait {
            offload_p_to_host: false,
        }
    }
}
fn hold_decode(
    policy: keel_router::policy::defaults::DefaultRouterPolicy,
) -> impl keel_router::RouterPolicy {
    keel_router::CompositePolicy {
        preprocess: policy.preprocess,
        prefill: policy.prefill,
        decode: HoldDecode,
        cache: policy.cache,
        handoff_lead: policy.handoff_lead,
    }
}
fn available_decoder(router: &mut RouterEndpoint<impl keel_router::RouterPolicy>) {
    use keel_router::wire::{ManagedRegistration, RegisterNodeReq, ReplicaRegistration};
    let r = router.router().cluster().prefill_replicas().next().unwrap();
    let reg = ManagedRegistration {
        base_slots_per_kind: vec![],
        active_slots_per_kind: vec![],
        role: ReplicaRole::Decode,
        tier: Some(TierId::new("fast")),
        ep_name: "d".into(),
        receipt: router.router().registration(r.id).cloned(),
        capabilities: r.capabilities.clone(),
        slots_per_kind: vec![128; r.capabilities.kv_kinds.len()],
        exports: vec![],
    };
    router
        .router_mut()
        .register_node(
            RegisterNodeReq {
                proc_name: "queued-decoder".into(),
                control_ep: "control".into(),
                link_addr: None,
                transport_peer_addr: "loopback:queued".into(),
                host_mem_bytes: 0,
                preprocess: None,
                host_pools: vec![],
                frontier_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(reg)],
                node_id: None,
                incarnation: Default::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
}

fn register_nodes(
    link: &Link,
    router: &mut RouterEndpoint<impl keel_router::RouterPolicy>,
    nodes: &mut [&mut NodeMaster],
) {
    for n in nodes.iter_mut() {
        n.start_register().expect("start_register");
    }
    let deadline = Instant::now() + Duration::from_secs(5);
    while nodes.iter().any(|n| !n.is_registered()) {
        link.poll();
        router.poll();
        for n in nodes.iter_mut() {
            n.poll();
            if let Some(err) = n.registration_error() {
                panic!("node registration failed: {err}");
            }
        }
        assert!(Instant::now() < deadline, "timed out registering nodes");
        thread::sleep(Duration::from_millis(2));
    }
}

fn submit_job_and_wait_reply(
    link: &Link,
    router: &mut RouterEndpoint<impl keel_router::RouterPolicy>,
    nodes: &mut [&mut NodeMaster],
    gw_ep: &mut Endpoint,
    router_addr: Addr,
    job: PreprocessedJob,
) {
    let deadline = Instant::now() + Duration::from_secs(5);
    let call_id = gw_ep
        .call(
            router_addr,
            &SUBMIT_JOB,
            job,
            CallOpts {
                prio: Prio::Normal,
                flush: Flush::Now,
                deadline: Some(deadline),
            },
        )
        .expect("SUBMIT_JOB call");

    loop {
        link.poll();
        router.poll();
        for n in nodes.iter_mut() {
            n.poll();
        }
        if let Some(Incoming::Reply { call, result }) = gw_ep.poll() {
            assert_eq!(call, call_id);
            let reply = result
                .expect("submit reply")
                .take(&SUBMIT_JOB)
                .expect("decode SubmitJobReply");
            assert!(reply.accepted, "job rejected: {:?}", reply.reject_error);
            return;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for SUBMIT_JOB reply"
        );
        thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn full_pd_disaggregation_rdma_handoff_and_sse_response_stream() {
    let observer = keel_observability::start(
        keel_observability::Config {
            stderr: false,
            sample_ratio: 1.0,
            ..Default::default()
        },
        "node-pd-test",
        None,
    )
    .unwrap();
    for (span, push, state_only) in [
        (false, true, false),
        (true, false, false),
        (true, true, false),
        (true, true, true),
        (true, false, true),
    ] {
        exercise_pd(span, push, state_only, None);
    }
    observer.flush();
    let trace = keel_observability::query(keel_observability::Query {
        view: keel_observability::View::Detail,
        request_id: format!("{PD_TRACE:032x}"),
        limit: 100,
        ..Default::default()
    })
    .unwrap()
    .records;
    let events = |name: &str| trace.iter().filter(|r| r.event == name).count();
    assert_eq!(events("node.received"), 2, "{trace:?}");
    assert_eq!(events("node.handoff_ready"), 1);
    assert_eq!(events("engine.first_sample"), 1);
    assert_eq!(events("node.generation_ended"), 1);
    let end = trace
        .iter()
        .find(|r| r.event == "node.response_transport")
        .unwrap();
    assert_eq!(end.fields["outcome"], "sent");
    assert!(end.fields["sent_bytes"].as_u64().unwrap() > 0);
    assert!(
        trace
            .iter()
            .filter(|r| matches!(r.component.as_str(), "node" | "engine" | "stream"))
            .all(|r| r.req_id == PD_REQ.to_string())
    );
    let physical: Vec<_> = trace
        .iter()
        .filter(|r| r.event == "engine.sequence_ended")
        .collect();
    assert_eq!(physical.len(), 2);
    assert_eq!(
        physical
            .iter()
            .filter(|r| r.fields["outcome"] == "handoff")
            .count(),
        1
    );
    assert!(
        physical
            .iter()
            .all(|r| r.fields["steps"].as_u64().unwrap() > 0)
    );
    assert!(
        trace
            .iter()
            .all(|r| !r.fields.contains_key("tokens") && !r.fields.contains_key("payload"))
    );
}

struct RouteDecode {
    stage: bool,
    baseline: keel_router::defaults::BaselineDecodePolicy,
    staged: Arc<AtomicBool>,
}
impl keel_router::DecodePolicy for RouteDecode {
    fn schedule_decode(
        &mut self,
        job: &keel_router::DecodeJobView<'_>,
        view: &keel_router::DecodeTierView<'_>,
    ) -> keel_router::DecodeDecision {
        if self.stage {
            if job.location == keel_router::HandoffLocation::OnPrefillGpu {
                return keel_router::DecodeDecision::Wait {
                    offload_p_to_host: true,
                };
            }
            assert_eq!(job.location, keel_router::HandoffLocation::OffloadedToHost);
            self.staged.store(true, Ordering::Release);
        }
        self.baseline.schedule_decode(job, view)
    }
}

fn local_trace(cfg: MockConfig, prompt: Vec<u32>) -> String {
    struct Sink;
    impl keel_engine::Output for Sink {
        fn append(&self, _: u32, _: &[u32]) -> bool {
            true
        }
        fn finish(&self, _: u32, _: FinishReason) -> bool {
            true
        }
    }
    let fabric = Fabric::new(FabricConfig::default()).unwrap();
    let cache = Arc::new(LocalCache::new(Domain::of(&cfg.capabilities())));
    let mut replica = build_mock_replica(
        cfg,
        &fabric,
        &Arc::new(Layouts::default()),
        &cache,
        32,
        8,
        ReplicaRole::Hybrid,
        Some(TierId::new("fast")),
        "local",
    )
    .spec
    .replica;
    let mut reference = None;
    for id in [1, 2] {
        replica
            .submit(keel_engine::Request {
                id,
                tokens: prompt.clone(),
                media: vec![],
                sampling: SamplingParams {
                    seed: 43,
                    ..Default::default()
                },
                max_new_tokens: 5,
                priority: 0,
                tenant: b"test-tenant".to_vec(),
                top_logprobs: None,
                extra: vec![],
                output: Arc::new(Sink),
            })
            .unwrap();
        let until = Instant::now() + Duration::from_secs(5);
        let output = 'drive: loop {
            replica.poll();
            for n in replica.take_notices() {
                match n {
                    keel_engine::Notice::Finished { tokens, .. } => break 'drive tokens,
                    keel_engine::Notice::Failed { error, .. } => panic!("{error}"),
                    _ => {}
                }
            }
            assert!(Instant::now() < until);
            thread::sleep(Duration::from_millis(1));
        };
        if let Some(ref baseline) = reference {
            assert_eq!(baseline, &output)
        }
        reference = Some(output);
    }
    reference
        .unwrap()
        .into_iter()
        .map(|t| format!("t{t} "))
        .collect()
}

#[test]
fn aligned_and_partial_cuts_match_uninterrupted_and_local_replay() {
    for n in [8, 10] {
        for (push, stage) in [(true, false), (false, false), (false, true)] {
            exercise_pd(true, push, false, Some((n, stage)));
        }
    }
}

// Isolate the instrumented request from other loopback sessions in the test process.
const PD_REQ: u64 = 723901;
const PD_TRACE: u128 = 0xbadu128 << 96 | PD_REQ as u128;

fn exercise_pd(span: bool, push: bool, state_only: bool, compare: Option<(usize, bool)>) {
    run_pd(span, push, state_only, compare, false);
}

#[test]
fn tp4_bound_push_stripes_full_pages_before_decode_activation() {
    run_pd(false, true, false, Some((64 * 16_383, false)), true);
}

fn run_pd(span: bool, push: bool, state_only: bool, compare: Option<(usize, bool)>, striped: bool) {
    let slots = if striped { 16_416 } else { 32 };
    let mock_cfg = MockConfig {
        model_id: "mock-pd-model".into(),
        variable_pages: span && !state_only,
        state_only,
        variable_frontier: span,
        reusable_frontier: span,
        ranks: if striped { 4 } else { 2 },
        replicated_pages: striped,
        page_tokens: if striped { 64 } else { 4 },
        max_batch_tokens: if striped { 8192 } else { 256 },
        vocab_size: 64,
        max_seqs: 8,
        max_queue_depth: 2,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        ..MockConfig::default()
    };

    let link = Link::new(LinkConfig {
        name: "pd-cluster".into(),
        ..LinkConfig::default()
    })
    .expect("create link");

    let router_ep = link
        .endpoint("router", EndpointOpts::default())
        .expect("router ep");
    let router_addr = router_ep.addr();
    let mut policy = default_policy();
    if striped {
        policy.handoff_lead = keel_router::LeadStepHandoffPolicy::new(2, 1);
    } else if !push {
        policy.handoff_lead = keel_router::policy::defaults::LeadStepHandoffPolicy::post_prefill();
    }
    let stage = compare.is_some_and(|(_, stage)| stage);
    let staged = Arc::new(AtomicBool::new(false));
    let policy = keel_router::CompositePolicy {
        decode: RouteDecode {
            stage,
            baseline: policy.decode,
            staged: staged.clone(),
        },
        preprocess: policy.preprocess,
        prefill: policy.prefill,
        cache: policy.cache,
        handoff_lead: policy.handoff_lead,
    };
    let mut router_svc = RouterEndpoint::new(
        // P must fetch the shared eight-token prefix from the previous D owner.
        Router::new(
            policy,
            RouterConfig {
                min_gather_tokens: 0,
                ..RouterConfig::default()
            },
        ),
        link.clone(),
        router_ep,
    );

    let mut gw_ep = link.endpoint("gw", EndpointOpts::default()).expect("gw ep");
    let ingress = IngressReturn {
        proc_name: link.name().into(),
        ep_id: gw_ep.id().0,
        link_addr: None,
    };

    let mt_pool = make_mt_pool();
    let stream_lane = mt_pool.lane("stream").unwrap();
    let factory: Arc<dyn StreamOutputFactory> = Arc::new(DummyOutputFactory::new(64));

    let p_name = format!("node-p-pd-{span}-{push}-{state_only}-{compare:?}");
    let p_fabric = Fabric::new(FabricConfig {
        name: p_name.clone(),
        ..FabricConfig::default()
    })
    .expect("prefill fabric");
    let p_layouts = Arc::new(Layouts::default());
    let p_caps = mock_cfg.capabilities();
    let p_domain = Domain::of(&p_caps);
    let p_local_cache = Arc::new(LocalCache::new(p_domain.clone()));
    let p_built = build_mock_replica(
        mock_cfg.clone(),
        &p_fabric,
        &p_layouts,
        &p_local_cache,
        slots,
        8,
        ReplicaRole::Prefill,
        None,
        "p0",
    );

    let p_ep = link
        .endpoint("node-p", EndpointOpts::default())
        .expect("p ep");
    let p_cfg = NodeMasterConfig {
        control_ep: "node-p".into(),
        heartbeat_interval: Duration::from_millis(100),
        stream_config: StreamConfig {
            min_tokens: 1,
            flush: Duration::from_millis(10),
            first_token_immediate: true,
            max_retries: 0,
        },
        ..NodeMasterConfig::new(router_addr, format!("loopback:{p_name}"))
    };
    let pools = if stage {
        let pool = HostPool::alloc_with_config(
            &p_fabric,
            p_local_cache.as_ref(),
            &p_layouts,
            &p_caps,
            &HostPoolConfig {
                slots: 16,
                handoff_staging_slots: 2,
                align: 64,
                ..Default::default()
            },
        )
        .unwrap();
        vec![HostPoolAttachment {
            pool,
            tier: CacheTier::HostLocal,
            domain: p_domain.clone(),
            slots_per_kind: vec![(KindId(0), 16)],
            handoff_staging_slots: 2,
            scope: keel_router::StorageScope::Local,
        }]
    } else {
        vec![]
    };
    let mut node_p = NodeMaster::new(
        p_cfg,
        link.clone(),
        p_ep,
        p_fabric.clone(),
        p_layouts.clone(),
        &mt_pool,
        stream_lane.clone(),
        factory.clone(),
        pools,
        vec![p_built.spec],
    )
    .expect("create node_p");

    let d_name = format!("node-d-pd-{span}-{push}-{state_only}-{compare:?}");
    let d_fabric = Fabric::new(FabricConfig {
        name: d_name.clone(),
        ..FabricConfig::default()
    })
    .expect("decode fabric");
    let d_layouts = Arc::new(Layouts::default());
    let d_local_cache = Arc::new(LocalCache::new(p_domain));
    let d_built = build_mock_replica(
        mock_cfg.clone(),
        &d_fabric,
        &d_layouts,
        &d_local_cache,
        slots,
        8,
        ReplicaRole::Decode,
        Some(TierId::new("fast")),
        "d0",
    );

    let d_ep = link
        .endpoint("node-d", EndpointOpts::default())
        .expect("d ep");
    let d_cfg = NodeMasterConfig {
        control_ep: "node-d".into(),
        heartbeat_interval: Duration::from_millis(100),
        stream_config: StreamConfig {
            min_tokens: 1,
            flush: Duration::from_millis(10),
            first_token_immediate: true,
            max_retries: 0,
        },
        ..NodeMasterConfig::new(router_addr, format!("loopback:{d_name}"))
    };
    let mut node_d = NodeMaster::new(
        d_cfg,
        link.clone(),
        d_ep,
        d_fabric,
        d_layouts.clone(),
        &mt_pool,
        stream_lane,
        factory,
        Vec::new(),
        vec![d_built.spec],
    )
    .expect("create node_d");

    register_nodes(&link, &mut router_svc, &mut [&mut node_p, &mut node_d]);

    // Verify local-to-global RegionId re-binding separated P and D global RegionIds.
    let p_global_kv = node_p
        .local_to_global_region(keel_engine::RegionId(0))
        .expect("node_p global kv region");
    let d_global_kv = node_d
        .local_to_global_region(keel_engine::RegionId(0))
        .expect("node_d global kv region");
    assert_ne!(p_global_kv, d_global_kv);

    // Leave room for generation when exercising the full context budget.
    let prompt: Vec<_> = (1..=compare.map_or(10, |c| c.0) as u32)
        .map(|i| if striped { i % 64 } else { i })
        .collect();
    let instrument = !span && push && !state_only && compare.is_none();
    let request = if instrument { PD_REQ } else { 1 };
    let mut job = make_job(
        request,
        "mock-pd-model",
        "fast",
        &p_built.domain,
        prompt.clone(),
        5,
        ingress.clone(),
    );
    if instrument {
        job.trace_id = PD_TRACE;
    }
    submit_job_and_wait_reply(
        &link,
        &mut router_svc,
        &mut [&mut node_p, &mut node_d],
        &mut gw_ep,
        router_addr,
        job,
    );

    // Drive full PD flow and collect SSE chunks directly at Gateway endpoint.
    let mut open_streams: HashMap<keel_link::StreamId, StreamRx> = HashMap::new();
    let mut head: Option<ResponseHead> = None;
    let mut chunks: Vec<EncodedChunk> = Vec::new();
    let mut stream_ended = false;

    let flow_deadline = Instant::now() + Duration::from_secs(if striped { 45 } else { 10 });
    while !(stream_ended && router_svc.router().active_count() == 0) {
        link.poll();
        router_svc.poll();
        node_p.poll();
        node_d.poll();

        while let Some(ev) = gw_ep.poll() {
            match ev {
                Incoming::StreamOpen(mut rx) => {
                    let h = rx.take_head(&RESPONSE_STREAM).expect("take ResponseHead");
                    head = Some(h);
                    open_streams.insert(rx.id(), rx);
                }
                Incoming::StreamItem { item, .. } => {
                    let chunk = item.take(&RESPONSE_STREAM).expect("take EncodedChunk");
                    chunks.push(chunk);
                }
                Incoming::StreamEnd { stream, result } => {
                    open_streams.remove(&stream);
                    assert!(
                        result.is_ok(),
                        "RESPONSE_STREAM ended with error: {result:?}"
                    );
                    stream_ended = true;
                }
                Incoming::Message(env) => {
                    panic!("unexpected gateway message {:?}", env.method());
                }
                _ => {}
            }
        }

        assert!(
            Instant::now() < flow_deadline,
            "timed out waiting for PD SSE flow (stream_ended={stream_ended}, active={})",
            router_svc.router().active_count()
        );
        thread::sleep(Duration::from_millis(2));
    }

    let head = head.expect("received ResponseHead");
    assert_eq!(head.req_id, ReqId(request));
    assert_eq!(head.status_code, 200);
    assert_eq!(head.content_type, "text/event-stream; charset=utf-8");
    assert!(head.is_stream);
    assert!(!chunks.is_empty());
    assert!(chunks.last().unwrap().is_final);

    // Verify SSE frames are valid OpenAI Chat Completion chunks ending with [DONE].
    let mut sse_bytes = Vec::new();
    for (idx, c) in chunks.iter().enumerate() {
        assert_eq!(c.seq, (idx + 1) as u64);
        sse_bytes.extend_from_slice(&c.payload);
    }
    let sse_text = String::from_utf8(sse_bytes).expect("utf-8 SSE stream");
    let mut combined_content = String::new();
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
        let val: Value = serde_json::from_str(data).expect("valid SSE JSON frame");
        assert_eq!(val["object"], "chat.completion.chunk");
        assert_eq!(val["model"], "mock-pd-model");
        if let Some(choice) = val["choices"].as_array().and_then(|a| a.first()) {
            if let Some(txt) = choice["delta"]["content"].as_str() {
                combined_content.push_str(txt);
            }
            if !choice["finish_reason"].is_null() {
                saw_finish = true;
            }
        }
        if !val["usage"].is_null() {
            saw_usage = true;
            assert_eq!(val["usage"]["prompt_tokens"], prompt.len());
            assert_eq!(val["usage"]["completion_tokens"], 5);
        }
    }
    assert!(
        saw_finish,
        "missing finish_reason frame in SSE:\n{sse_text}"
    );
    assert!(saw_usage, "missing usage frame in SSE:\n{sse_text}");
    assert!(saw_done, "missing [DONE] sentinel in SSE:\n{sse_text}");
    assert!(
        !combined_content.is_empty(),
        "expected non-empty streamed content"
    );
    assert_eq!(node_p.active_prefill_count(), 0);
    assert_eq!(node_d.active_decode_count(), 0);
    assert!(
        !push
            || node_p
                .catalog()
                .is_imported(keel_engine::RegionId(d_global_kv.0)),
        "Prefill NodeMaster should have lazily imported Decode NodeMaster's global KV region for P-Push"
    );

    if striped {
        assert!(node_p.pre_transfer_push_count() > 0);
        assert!(node_p.final_delta_push_count() > 0);
        assert!(node_d.handoff_commit_received_count() > 0);
        let bytes = p_fabric
            .metrics()
            .into_iter()
            .find(|(k, _)| k == "loopback.bytes")
            .unwrap()
            .1 as u64;
        let page = mock_cfg.slot_bytes;
        let full = prompt.len() as u64 / u64::from(mock_cfg.page_tokens);
        // The rank-private Handoff state remains a separate four-rank write.
        let remote_kv = bytes - 4 * page;
        let direct_kv = full * page * 4;
        assert_eq!(remote_kv * 4, direct_kv);
        let read = |layouts: &Layouts, region| {
            layouts
                .ranks(region)
                .unwrap()
                .iter()
                .map(|r| {
                    let keel_transport::RegionRef::Local(local) = &r.region else {
                        panic!()
                    };
                    // SAFETY: both nodes have drained the request. These fixed SlotMajor
                    // host registrations remain owned by the two running mock replicas.
                    let data = unsafe {
                        std::slice::from_raw_parts(local.host_ptr().unwrap(), local.len() as usize)
                    };
                    data.chunks_exact(page as usize)
                        .filter(|b| b.iter().any(|&v| v != 0))
                        .map(<[u8]>::to_vec)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };
        let src = read(&p_layouts, keel_engine::RegionId(p_global_kv.0));
        let dst = read(&d_layouts, keel_engine::RegionId(d_global_kv.0));
        assert_eq!(src[0].len(), full as usize);
        assert_eq!(dst.len(), 4);
        for rank in dst {
            assert!(rank.starts_with(&src[0]));
        }
        return;
    }
    if compare.is_some() {
        assert_eq!(stage, staged.load(Ordering::Acquire));
        assert_eq!(combined_content, local_trace(mock_cfg, prompt));
        return;
    }
    if !span {
        assert_eq!(node_d.handoff_commit_received_count(), 1);
        // Restore one page per wave so the router can bind D on the lead
        // before P reports the completed gather and takes prefix ownership.
        let replica = node_p.replica_ids()[0];
        node_p
            .replica_mut(replica)
            .unwrap()
            .set_chunked_restore_config(keel_engine::ChunkedRestoreConfig {
                threshold_pages: 1,
                wave_pages: 1,
                max_inflight_waves: 1,
                ..Default::default()
            });
    }
    // Submit a second request sharing the first 2 full pages -> verify prefix hit!
    let mut prompt2 = if span {
        prompt.clone()
    } else {
        prompt[..8].to_vec()
    };
    prompt2.extend_from_slice(&[20, 21]);
    let job2 = make_job(
        2,
        "mock-pd-model",
        "fast",
        &p_built.domain,
        prompt2,
        3,
        ingress,
    );
    submit_job_and_wait_reply(
        &link,
        &mut router_svc,
        &mut [&mut node_p, &mut node_d],
        &mut gw_ep,
        router_addr,
        job2,
    );

    let mut chunks2 = Vec::new();
    let mut ended2 = false;
    let deadline2 = Instant::now() + Duration::from_secs(10);
    while !(ended2 && router_svc.router().active_count() == 0) {
        link.poll();
        router_svc.poll();
        node_p.poll();
        node_d.poll();
        while let Some(ev) = gw_ep.poll() {
            match ev {
                Incoming::StreamOpen(mut rx) => {
                    let h = rx.take_head(&RESPONSE_STREAM).expect("take head 2");
                    assert_eq!(h.req_id, ReqId(2));
                    open_streams.insert(rx.id(), rx);
                }
                Incoming::StreamItem { item, .. } => {
                    chunks2.push(item.take(&RESPONSE_STREAM).expect("take chunk 2"));
                }
                Incoming::StreamEnd { stream, result } => {
                    open_streams.remove(&stream);
                    assert!(result.is_ok());
                    ended2 = true;
                }
                _ => {}
            }
        }
        assert!(Instant::now() < deadline2, "timed out on second PD request");
        thread::sleep(Duration::from_millis(2));
    }

    let sse2 = String::from_utf8(
        chunks2
            .into_iter()
            .flat_map(|c| c.payload)
            .collect::<Vec<u8>>(),
    )
    .unwrap();
    let mut cached_tokens = 0u64;
    for line in sse2.lines() {
        if let Some(data) = line.strip_prefix("data: ")
            && data != "[DONE]"
            && let Ok(val) = serde_json::from_str::<Value>(data)
            && let Some(c) = val["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64()
        {
            cached_tokens = c;
        }
    }
    assert_eq!(
        cached_tokens,
        if state_only { 0 } else { 8 },
        "only complete physical pages count toward this hit"
    );
    if span {
        assert_eq!(
            router_svc
                .router()
                .cache()
                .checkpoint_grants(&p_built.domain),
            1
        );
        return;
    }
    assert_eq!(node_d.handoff_commit_received_count(), 2);
    // P-Push sealed the first request's prompt pages directly onto D's decode lease, so D
    // already holds both prefix pages locally without needing to pull from P.
    let cache_dom = CacheDomain::from_capabilities(&p_caps);
    let job2_keys = {
        let salt = KeySalt::new(&p_built.domain, b"test-tenant");
        let mut keys = Vec::new();
        page_keys(&salt, &prompt[..8], &[], &mut keys);
        keys.into_iter().map(|k| PageKey(k.0)).collect::<Vec<_>>()
    };
    let d_hit =
        router_svc
            .router()
            .cache()
            .query_prefix(&cache_dom, &job2_keys, &[], Some(&[d_global_kv]));
    assert_eq!(
        d_hit.local_pages, 2,
        "P-Push should seal prompt pages onto D's workspace so follow-up requests hit D locally"
    );
    assert!(
        !node_d
            .catalog()
            .is_imported(keel_engine::RegionId(p_global_kv.0)),
        "Decode NodeMaster should satisfy prefix hit locally without importing P's KV region"
    );
}

#[test]
fn cancel_mid_stream_aborts_decode_and_releases_leases() {
    interrupt_stream(false);
    interrupt_stream(true);
}

fn interrupt_stream(drop_receiver: bool) {
    let mock_cfg = MockConfig {
        model_id: "mock-cancel-model".into(),
        page_tokens: 4,
        vocab_size: 64,
        max_seqs: 8,
        max_queue_depth: 1,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        ..MockConfig::default()
    };

    let link = Link::new(LinkConfig {
        name: "cancel-cluster".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let mut router_svc = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );

    let mut gw_ep = link.endpoint("gw", EndpointOpts::default()).unwrap();
    let ingress = IngressReturn {
        proc_name: link.name().into(),
        ep_id: gw_ep.id().0,
        link_addr: None,
    };

    let mt_pool = make_mt_pool();
    let stream_lane = mt_pool.lane("stream").unwrap();
    let factory: Arc<dyn StreamOutputFactory> = Arc::new(DummyOutputFactory::new(64));

    let p_fabric = Fabric::new(FabricConfig {
        name: "node-p-cancel".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let p_layouts = Arc::new(Layouts::default());
    let domain = Domain::of(&mock_cfg.capabilities());
    let p_cache = Arc::new(LocalCache::new(domain.clone()));
    let p_built = build_mock_replica(
        mock_cfg.clone(),
        &p_fabric,
        &p_layouts,
        &p_cache,
        64,
        8,
        ReplicaRole::Prefill,
        None,
        "p0",
    );
    let p_ep = link.endpoint("node-p", EndpointOpts::default()).unwrap();
    let mut node_p = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-p".into(),
            ..NodeMasterConfig::new(router_addr, "loopback:node-p-cancel")
        },
        link.clone(),
        p_ep,
        p_fabric,
        p_layouts,
        &mt_pool,
        stream_lane.clone(),
        factory.clone(),
        Vec::new(),
        vec![p_built.spec],
    )
    .unwrap();

    let d_fabric = Fabric::new(FabricConfig {
        name: "node-d-cancel".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let d_layouts = Arc::new(Layouts::default());
    let d_cache = Arc::new(LocalCache::new(domain));
    let d_built = build_mock_replica(
        mock_cfg,
        &d_fabric,
        &d_layouts,
        &d_cache,
        64,
        8,
        ReplicaRole::Decode,
        Some(TierId::new("fast")),
        "d0",
    );
    let d_ep = link.endpoint("node-d", EndpointOpts::default()).unwrap();
    let mut node_d = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-d".into(),
            stream_config: StreamConfig {
                min_tokens: 1,
                flush: Duration::from_millis(5),
                first_token_immediate: true,
                max_retries: 0,
            },
            ..NodeMasterConfig::new(router_addr, "loopback:node-d-cancel")
        },
        link.clone(),
        d_ep,
        d_fabric,
        d_layouts,
        &mt_pool,
        stream_lane,
        factory,
        Vec::new(),
        vec![d_built.spec],
    )
    .unwrap();

    register_nodes(&link, &mut router_svc, &mut [&mut node_p, &mut node_d]);

    // Request a long generation so we can cancel mid-stream right after the first chunk arrives.
    let job = make_job(
        99,
        "mock-cancel-model",
        "fast",
        &p_built.domain,
        vec![1, 2, 3, 4, 5, 6],
        200,
        ingress,
    );
    submit_job_and_wait_reply(
        &link,
        &mut router_svc,
        &mut [&mut node_p, &mut node_d],
        &mut gw_ep,
        router_addr,
        job,
    );

    let mut open_streams: HashMap<keel_link::StreamId, StreamRx> = HashMap::new();
    let mut sent_cancel = false;
    let mut saw_stream_end = false;
    let mut saw_item = false;

    let cancel_deadline = Instant::now() + Duration::from_secs(10);
    while !(sent_cancel
        && (drop_receiver || saw_stream_end)
        && router_svc.router().active_count() == 0
        && node_d.is_drained())
    {
        link.poll();
        router_svc.poll();
        node_p.poll();
        node_d.poll();

        while let Some(ev) = gw_ep.poll() {
            match ev {
                Incoming::StreamOpen(mut rx) => {
                    let h = rx.take_head(&RESPONSE_STREAM).expect("head");
                    assert_eq!(h.req_id, ReqId(99));
                    open_streams.insert(rx.id(), rx);
                }
                Incoming::StreamItem { item, .. } => {
                    let _ = item.take(&RESPONSE_STREAM).expect("chunk");
                    saw_item = true;
                    if !sent_cancel {
                        sent_cancel = true;
                        if drop_receiver {
                            open_streams.clear();
                            continue;
                        }
                        gw_ep
                            .send(
                                router_addr,
                                &CANCEL_JOB,
                                CancelJobMsg { req_id: ReqId(99) },
                                SendOpts {
                                    prio: Prio::Urgent,
                                    flush: Flush::Now,
                                },
                            )
                            .expect("send CANCEL_JOB");
                    }
                }
                Incoming::StreamEnd { stream, .. } => {
                    open_streams.remove(&stream);
                    saw_stream_end = true;
                }
                _ => {}
            }
        }

        assert!(
            Instant::now() < cancel_deadline,
            "cancel flow timed out (sent_cancel={sent_cancel}, saw_stream_end={saw_stream_end}, active={})",
            router_svc.router().active_count()
        );
        thread::sleep(Duration::from_millis(2));
    }

    assert!(saw_item, "expected at least one chunk before cancel");
    assert_eq!(router_svc.router().active_count(), 0);
    assert_eq!(node_d.active_decode_count(), 0);
}

#[test]
fn background_reclaim_move_evicts_gpu_pages_to_host_pool() {
    let mock_cfg = MockConfig {
        model_id: "mock-reclaim-model".into(),
        page_tokens: 4,
        vocab_size: 64,
        max_seqs: 4,
        max_queue_depth: 2,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        ..MockConfig::default()
    };

    let mut policy = default_policy();
    policy.cache.low_free_percent = 50;
    policy.cache.target_free_percent = 75;
    let link = Link::new(LinkConfig {
        name: "reclaim-cluster".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let mut router_svc = RouterEndpoint::new(
        Router::new(hold_decode(policy), RouterConfig::default()),
        link.clone(),
        router_ep,
    );

    let mut gw_ep = link.endpoint("gw", EndpointOpts::default()).unwrap();
    let ingress = IngressReturn {
        proc_name: link.name().into(),
        ep_id: gw_ep.id().0,
        link_addr: None,
    };

    let mt_pool = make_mt_pool();
    let stream_lane = mt_pool.lane("stream").unwrap();
    let factory: Arc<dyn StreamOutputFactory> = Arc::new(DummyOutputFactory::new(64));

    let fabric = Fabric::new(FabricConfig {
        name: "node-p-reclaim".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let layouts = Arc::new(Layouts::default());
    let caps = mock_cfg.capabilities();
    let domain = Domain::of(&caps);
    let cache_domain = CacheDomain::from_capabilities(&caps);
    let local_cache = Arc::new(LocalCache::new(domain.clone()));

    let host_pool = HostPool::alloc_with_config(
        &fabric,
        local_cache.as_ref(),
        &layouts,
        &caps,
        &HostPoolConfig {
            slots: 16,
            handoff_staging_slots: 0,
            opts: HostOpts::default(),
            align: 64,
            next_pool: None,
        },
    )
    .expect("alloc HostPool");

    // Tight 4-slot GPU workspace so sealing 3 pages drops free space below 50%.
    let built = build_mock_replica(
        mock_cfg,
        &fabric,
        &layouts,
        &local_cache,
        4,
        2,
        ReplicaRole::Prefill,
        None,
        "p0",
    );

    let p_ep = link.endpoint("node-p", EndpointOpts::default()).unwrap();
    let mut node_p = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-p".into(),
            ..NodeMasterConfig::new(router_addr, "loopback:node-p-reclaim")
        },
        link.clone(),
        p_ep,
        fabric,
        layouts,
        &mt_pool,
        stream_lane,
        factory,
        vec![HostPoolAttachment {
            pool: host_pool,
            tier: CacheTier::HostLocal,
            domain: cache_domain.clone(),
            slots_per_kind: vec![(KindId(0), 16)],
            handoff_staging_slots: 0,
            scope: keel_router::StorageScope::Local,
        }],
        vec![built.spec],
    )
    .unwrap();

    register_nodes(&link, &mut router_svc, &mut [&mut node_p]);
    available_decoder(&mut router_svc);

    // Submit a 12-token (3 full pages) job; the decoder waits at the policy gate.
    let job = make_job(
        7,
        "mock-reclaim-model",
        "fast",
        &domain,
        vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        4,
        ingress,
    );
    let page_keys_vec = job.page_keys.clone();
    submit_job_and_wait_reply(
        &link,
        &mut router_svc,
        &mut [&mut node_p],
        &mut gw_ep,
        router_addr,
        job,
    );

    // Wait until Prefill completes and enters Router's DecodeQueue.
    let prefill_deadline = Instant::now() + Duration::from_secs(5);
    while router_svc.router().decode_queue_len() == 0 {
        link.poll();
        router_svc.poll();
        node_p.poll();
        assert!(
            Instant::now() < prefill_deadline,
            "prefill did not complete"
        );
        thread::sleep(Duration::from_millis(2));
    }

    // Cancel from DecodeQueue to unpin the Prefill GPU lease while keeping sealed pages in GPU LRU.
    gw_ep
        .send(
            router_addr,
            &CANCEL_JOB,
            CancelJobMsg { req_id: ReqId(7) },
            SendOpts {
                prio: Prio::Urgent,
                flush: Flush::Now,
            },
        )
        .unwrap();

    let cancel_deadline = Instant::now() + Duration::from_secs(5);
    while router_svc.router().decode_queue_len() > 0 {
        link.poll();
        router_svc.poll();
        node_p.poll();
        assert!(Instant::now() < cancel_deadline);
        thread::sleep(Duration::from_millis(2));
    }

    // Trigger cache maintenance: Router dispatches RECLAIM_MOVE -> NodeMaster executes via KvMover
    // -> sends RECLAIM_DONE -> pages migrate from GPU workspace into LocalWarm HostPool.
    router_svc.router_mut().drive_cache_maintenance();
    let reclaim_deadline = Instant::now() + Duration::from_secs(5);
    loop {
        link.poll();
        router_svc.poll();
        node_p.poll();

        let occ = router_svc.router().cache().pool_occupancies();
        let host_used = occ
            .iter()
            .find(|p| p.kind == KindId(0) && p.quota == 16)
            .map(|p| p.used)
            .unwrap_or(0);
        let gpu_entry = occ.iter().find(|p| p.kind == KindId(0) && p.quota == 4);
        let gpu_used = gpu_entry.map(|p| p.used).unwrap_or(u32::MAX);
        let gpu_free = gpu_entry.map(|p| p.available).unwrap_or(0);
        if host_used == 3 && gpu_used == 0 && gpu_free == 4 {
            break;
        }
        assert!(
            Instant::now() < reclaim_deadline,
            "timed out waiting for RECLAIM_MOVE completion (occ={occ:?})"
        );
        thread::sleep(Duration::from_millis(2));
    }

    // Prefix pages must still be globally cached (now served from HostPool).
    let hit = router_svc
        .router()
        .cache()
        .query_prefix(&cache_domain, &page_keys_vec, &[], None);
    assert_eq!(hit.usable_pages, 3);
}

#[test]
fn node_master_source_attaches_and_drives_on_keel_runtime() {
    let mock_cfg = MockConfig {
        model_id: "mock-rt-model".into(),
        page_tokens: 4,
        vocab_size: 64,
        max_seqs: 4,
        max_queue_depth: 2,
        has_boundary: false,
        has_handoff: false,
        support_spec: false,
        ..MockConfig::default()
    };

    let link = Link::new_runtime(LinkConfig {
        name: "rt-cluster".into(),
        ..LinkConfig::default()
    })
    .expect("runtime link");
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let router_svc = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );

    let mt_pool = make_mt_pool();
    let stream_lane = mt_pool.lane("stream").unwrap();
    let factory: Arc<dyn StreamOutputFactory> = Arc::new(DummyOutputFactory::new(64));

    let fabric = Fabric::new(FabricConfig {
        name: "node-p-rt".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let layouts = Arc::new(Layouts::default());
    let domain = Domain::of(&mock_cfg.capabilities());
    let local_cache = Arc::new(LocalCache::new(domain));
    let built = build_mock_replica(
        mock_cfg,
        &fabric,
        &layouts,
        &local_cache,
        16,
        0,
        ReplicaRole::Prefill,
        None,
        "p0",
    );

    let p_ep = link.endpoint("node-p", EndpointOpts::default()).unwrap();
    let mut node = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-p".into(),
            heartbeat_interval: Duration::from_millis(20),
            ..NodeMasterConfig::new(router_addr, "loopback:node-p-rt")
        },
        link.clone(),
        p_ep,
        fabric,
        layouts,
        &mt_pool,
        stream_lane,
        factory,
        Vec::new(),
        vec![built.spec],
    )
    .unwrap();

    // Verify heartbeats fire on the runtime loop via the preprocess load hook.
    let heartbeat_fired = Arc::new(AtomicBool::new(false));
    let hb_flag = heartbeat_fired.clone();
    node.set_preprocess_load_provider(Box::new(move || {
        hb_flag.store(true, Ordering::Release);
        keel_router::wire::PreprocessLoadReport::default()
    }));

    node.start_register().expect("start_register");

    let link_source = link
        .runtime_source(|_, _| keel_runtime::Flow::Idle)
        .expect("link source");

    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("node-master-loop"))
        .build()
        .expect("build runtime");
    let loop_handle = rt.loop_handle(keel_runtime::LoopId(0));

    let _link_handle = loop_handle.attach(link_source);
    let _router_handle =
        loop_handle.attach(RouterSource::new(router_svc, Duration::from_millis(10)));
    let control = NodeControl::attach(&loop_handle, node).unwrap();
    let source_handle = control.handle().clone();

    let deadline = Instant::now() + Duration::from_secs(5);
    while !heartbeat_fired.load(Ordering::Acquire) {
        assert!(
            Instant::now() < deadline,
            "NodeMasterSource did not register and emit heartbeat"
        );
        thread::sleep(Duration::from_millis(5));
    }

    assert!(source_handle.error().is_none());
    // The owning loop has to return from this callback to process detach.
    let (tx, rx) = std::sync::mpsc::channel();
    loop_handle.post(move |_| {
        control.drain_and_wait(Duration::from_secs(30));
        drop(control);
        tx.send(()).unwrap();
    });
    rx.recv_timeout(Duration::from_secs(3))
        .expect("loop stalled during shutdown");
    while !source_handle.is_finished() {
        assert!(Instant::now() < deadline, "source did not detach");
        thread::sleep(Duration::from_millis(1));
    }
    rt.shutdown();
}

#[test]
fn deferred_decode_media_rpc_precedes_prefill_execution() {
    let mock_cfg = MockConfig {
        model_id: "mock-vlm-model".into(),
        page_tokens: 4,
        vocab_size: 64,
        max_seqs: 4,
        max_queue_depth: 2,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        ..MockConfig::default()
    };

    let link = Link::new(LinkConfig {
        name: "media-cluster".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let mut router_svc = RouterEndpoint::new(
        Router::new(hold_decode(default_policy()), RouterConfig::default()),
        link.clone(),
        router_ep,
    );

    let mut gw_ep = link.endpoint("gw", EndpointOpts::default()).unwrap();
    let mut pp_ep = link
        .endpoint("preprocess", EndpointOpts::default())
        .unwrap();
    let ingress = IngressReturn {
        proc_name: link.name().into(),
        ep_id: gw_ep.id().0,
        link_addr: None,
    };

    let mt_pool = make_mt_pool();
    let stream_lane = mt_pool.lane("stream").unwrap();
    let factory: Arc<dyn StreamOutputFactory> = Arc::new(DummyOutputFactory::new(64));

    let fabric = Fabric::new(FabricConfig {
        name: "node-p-vlm".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let layouts = Arc::new(Layouts::default());
    let domain = Domain::of(&mock_cfg.capabilities());
    let local_cache = Arc::new(LocalCache::new(domain.clone()));
    let built = build_mock_replica(
        mock_cfg,
        &fabric,
        &layouts,
        &local_cache,
        16,
        4,
        ReplicaRole::Prefill,
        None,
        "p0",
    );

    let p_ep = link.endpoint("node-p", EndpointOpts::default()).unwrap();
    let mut node_p = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-p".into(),
            preprocess_ep: "preprocess".into(),
            ..NodeMasterConfig::new(router_addr, "loopback:node-p-vlm")
        },
        link.clone(),
        p_ep,
        fabric,
        layouts,
        &mt_pool,
        stream_lane,
        factory,
        Vec::new(),
        vec![built.spec],
    )
    .unwrap();

    register_nodes(&link, &mut router_svc, &mut [&mut node_p]);
    available_decoder(&mut router_svc);

    let media_id = [0u8; 16];
    let mut job = make_job(
        55,
        "mock-vlm-model",
        "fast",
        &domain,
        vec![1, 2, 3, 4, 5, 6],
        4,
        ingress,
    );
    job.media_spans.push(MediaSpanInput {
        start_token: 1,
        end_token: 3,
        media_id,
    });
    job.media_blobs.push(MediaBlobRef {
        worker_proc: link.name().into(),
        worker_ep: String::new(),
        worker_link_addr: None,
        blob_id: 777,
        media_id,
        compressed_bytes: 128,
        target_width: 28,
        target_height: 28,
        grid_h: 2,
        grid_w: 2,
    });

    // Use more than one window. Hold all responses in each turn and
    // deliver them in reverse order to exercise call-to-image ownership.
    for index in 1..42u8 {
        let mut blob = job.media_blobs[0].clone();
        blob.media_id = [index; 16];
        blob.blob_id += u64::from(index);
        job.media_blobs.push(blob);
    }
    submit_job_and_wait_reply(
        &link,
        &mut router_svc,
        &mut [&mut node_p],
        &mut gw_ep,
        router_addr,
        job,
    );

    let mut received = std::collections::HashSet::new();
    let deadline = Instant::now() + Duration::from_secs(5);
    while router_svc.router().decode_queue_len() == 0 {
        link.poll();
        router_svc.poll();
        node_p.poll();

        let mut turn = Vec::new();
        while let Some(ev) = pp_ep.poll() {
            if let Incoming::Request(req) = ev
                && req.method() == DECODE_MEDIA.id()
            {
                let (dreq, resp) = req.take(&DECODE_MEDIA).expect("take DECODE_MEDIA");
                assert_eq!(dreq.req_id, ReqId(55));
                assert_eq!(router_svc.router().active_count(), 0);
                assert_eq!(router_svc.router().prefill_queue_pinned_pages(), 0);
                assert!(
                    router_svc
                        .router()
                        .cache()
                        .pool_occupancies()
                        .iter()
                        .all(|p| p.used == 0)
                );
                assert_eq!(node_p.active_prefill_count(), 0);
                assert!(received.insert(dreq.blob_id));
                assert_eq!(dreq.target_width, 28);
                assert_eq!(dreq.target_height, 28);
                turn.push((dreq.blob_id, resp));
            }
        }
        assert!(turn.len() <= 8);
        for (blob_id, resp) in turn.into_iter().rev() {
            resp.reply_bulk(Ok(DecodeMediaReply {
                media_id: [(blob_id - 777) as u8; 16],
                width: 28,
                height: 28,
                grid_h: 2,
                grid_w: 2,
                rgb8: vec![42u8; 28 * 28 * 3],
            }))
            .expect("reply DECODE_MEDIA");
        }

        assert!(
            Instant::now() < deadline,
            "timed out waiting for media prefill"
        );
        thread::sleep(Duration::from_millis(2));
    }

    assert_eq!(received.len(), 42);
}

#[derive(Clone)]
struct FailAtTokenParser {
    fail_on: Option<usize>,
    attempts: Arc<AtomicU64>,
    recover: bool,
    seen: usize,
}

impl OutputParser for FailAtTokenParser {
    fn push(
        &mut self,
        _token: u32,
        text: &str,
        events: &mut Vec<OutputEvent>,
    ) -> Result<(), OutputError> {
        self.seen += 1;
        if self.fail_on.is_some_and(|n| self.seen >= n) {
            return Err(OutputError {
                code: "invalid_tool_call",
                message: "simulated parser error",
                internal: true,
            });
        }
        if !text.is_empty() {
            events.push(OutputEvent::Content(text.to_owned()));
        }
        Ok(())
    }

    fn finish(
        &mut self,
        _reason: FinishReason,
        _events: &mut Vec<OutputEvent>,
    ) -> Result<(), OutputError> {
        if self.fail_on.is_none() {
            let previous = self.attempts.fetch_add(1, Ordering::Relaxed);
            if self.recover && previous > 0 {
                return Ok(());
            }
            return Err(OutputError {
                code: "invalid_tool_call",
                message: "incomplete tool at end of generation",
                internal: false,
            });
        }
        Ok(())
    }

    fn snapshot(&self) -> Box<dyn OutputParser> {
        Box::new(self.clone())
    }

    fn holding(&self) -> bool {
        false
    }

    fn usage(&self) -> Usage {
        Usage {
            completion_tokens: self.seen,
            reasoning_tokens: 0,
        }
    }
}

struct FailingOutputFactory {
    attempts: Arc<AtomicU64>,
    detokenizer: Detokenizer,
}

impl StreamOutputFactory for FailingOutputFactory {
    fn build_stream(
        &self,
        _model_id: &str,
        output_init: &[u8],
        stop_strings: Vec<String>,
    ) -> Result<StreamInit, String> {
        let fail_on = match output_init {
            b"fail_mid" => Some(2),
            b"fail_finish" | b"retry_once" => None,
            _ => Some(1),
        };
        Ok(StreamInit {
            parser: Box::new(FailAtTokenParser {
                fail_on,
                seen: 0,
                recover: output_init == b"retry_once",
                attempts: self.attempts.clone(),
            }),
            detokenizer: self.detokenizer.clone(),
            stop: stop_strings,
        })
    }
}

#[test]
fn decode_errors_return_true_http_500_for_buffered_and_sse_error_for_streaming() {
    let mock_cfg = MockConfig {
        model_id: "mock-err-model".into(),
        page_tokens: 4,
        vocab_size: 64,
        max_seqs: 8,
        max_queue_depth: 2,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        ..MockConfig::default()
    };

    let link = Link::new(LinkConfig {
        name: "node-err-test".into(),
        ..LinkConfig::default()
    })
    .expect("create link");
    let router_ep = link
        .endpoint("router", EndpointOpts::default())
        .expect("router ep");
    let router_addr = router_ep.addr();
    let mut router_svc = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );
    let mut gw_ep = link
        .endpoint("gateway", EndpointOpts::default())
        .expect("gw ep");
    let ingress = IngressReturn {
        proc_name: link.name().into(),
        ep_id: gw_ep.id().0,
        link_addr: None,
    };

    let mt_pool = make_mt_pool();
    let stream_lane = mt_pool.lane("stream").expect("stream lane");

    let p_caps = mock_cfg.capabilities();
    let domain = Domain::of(&p_caps);

    // Prefill node
    let p_fabric = Fabric::new(FabricConfig {
        name: "err-p".into(),
        ..FabricConfig::default()
    })
    .expect("p fabric");
    let p_layouts = Arc::new(Layouts::default());
    let p_local_cache = Arc::new(LocalCache::new(domain.clone()));
    let p_built = build_mock_replica(
        mock_cfg.clone(),
        &p_fabric,
        &p_layouts,
        &p_local_cache,
        32,
        8,
        ReplicaRole::Prefill,
        None,
        "p-rep",
    );
    let p_ep = link
        .endpoint("node-p", EndpointOpts::default())
        .expect("p ep");
    let mut node_p = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-p".into(),
            ..NodeMasterConfig::new(router_addr, "loopback:err-p")
        },
        link.clone(),
        p_ep,
        p_fabric,
        p_layouts,
        &mt_pool,
        stream_lane.clone(),
        Arc::new(DummyOutputFactory::new(64)),
        Vec::new(),
        vec![p_built.spec],
    )
    .expect("node_p");

    // Decode node with FailingOutputFactory
    let d_fabric = Fabric::new(FabricConfig {
        name: "err-d".into(),
        ..FabricConfig::default()
    })
    .expect("d fabric");
    let d_layouts = Arc::new(Layouts::default());
    let d_local_cache = Arc::new(LocalCache::new(domain.clone()));
    let d_built = build_mock_replica(
        mock_cfg,
        &d_fabric,
        &d_layouts,
        &d_local_cache,
        32,
        8,
        ReplicaRole::Decode,
        Some(TierId::new("fast")),
        "d-rep",
    );
    let d_ep = link
        .endpoint("node-d", EndpointOpts::default())
        .expect("d ep");
    let attempts = Arc::new(AtomicU64::new(0));
    let mut node_d = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-d".into(),
            stream_config: StreamConfig {
                min_tokens: 1,
                flush: Duration::from_millis(1),
                first_token_immediate: true,
                max_retries: 2,
            },
            ..NodeMasterConfig::new(router_addr, "loopback:err-d")
        },
        link.clone(),
        d_ep,
        d_fabric,
        d_layouts,
        &mt_pool,
        stream_lane,
        Arc::new(FailingOutputFactory {
            attempts: attempts.clone(),
            detokenizer: synthetic_detokenizer(64),
        }),
        Vec::new(),
        vec![d_built.spec],
    )
    .expect("node_d");

    register_nodes(&link, &mut router_svc, &mut [&mut node_p, &mut node_d]);

    let mut open_streams: HashMap<keel_link::StreamId, StreamRx> = HashMap::new();
    // Cover a greedy failure, exhaustion, a terminal handoff token and a decode tail.
    for (job_id, failure, budget, temperature, expected_attempts) in [
        (901, b"fail_first".as_slice(), 4, 1.0, 0),
        (903, b"fail_finish".as_slice(), 4, 0.0, 1),
        (904, b"fail_finish".as_slice(), 4, 1.0, 3),
        (905, b"retry_once".as_slice(), 1, 1.0, 2),
        (906, b"retry_once".as_slice(), 5, 1.0, 2),
    ] {
        attempts.store(0, Ordering::Relaxed);
        let mut job_buf = make_job(
            job_id,
            "mock-err-model",
            "fast",
            &domain,
            vec![1, 2, 3, 4],
            budget,
            ingress.clone(),
        );
        job_buf.sampling.temperature = temperature;
        job_buf.stream = false;
        job_buf.output_init = failure.to_vec();
        submit_job_and_wait_reply(
            &link,
            &mut router_svc,
            &mut [&mut node_p, &mut node_d],
            &mut gw_ep,
            router_addr,
            job_buf,
        );

        let mut buf_head: Option<ResponseHead> = None;
        let mut buf_chunks: Vec<EncodedChunk> = Vec::new();
        let mut ended = false;
        let deadline = Instant::now() + Duration::from_secs(10);
        while !(ended && router_svc.router().active_count() == 0 && node_d.is_drained()) {
            link.poll();
            router_svc.poll();
            node_p.poll();
            node_d.poll();
            while let Some(ev) = gw_ep.poll() {
                match ev {
                    Incoming::StreamOpen(mut rx) => {
                        buf_head = Some(rx.take_head(&RESPONSE_STREAM).unwrap());
                        open_streams.insert(rx.id(), rx);
                    }
                    Incoming::StreamItem { item, .. } => {
                        buf_chunks.push(item.take(&RESPONSE_STREAM).unwrap());
                    }
                    Incoming::StreamEnd { stream, result } => {
                        open_streams.remove(&stream);
                        assert!(result.is_ok());
                        ended = true;
                    }
                    _ => {}
                }
            }
            assert!(Instant::now() < deadline, "timed out on non-stream error");
            thread::sleep(Duration::from_millis(2));
        }
        let buf_head = buf_head.expect("buffered error head");
        assert_eq!(
            attempts.load(Ordering::Relaxed),
            expected_attempts,
            "job {job_id}"
        );
        assert_eq!(buf_head.content_type, "application/json");
        assert!(!buf_head.is_stream);
        assert_eq!(buf_chunks.len(), 1);
        assert!(buf_chunks[0].is_final);
        let body: Value = serde_json::from_slice(&buf_chunks[0].payload).unwrap();
        if failure == b"retry_once" {
            assert_eq!(buf_head.status_code, 200, "{body}");
            assert_eq!(body["usage"]["completion_tokens"], budget, "{body}");
        } else {
            assert_eq!(buf_head.status_code, 500, "{body}");
            assert_eq!(body["error"]["type"], "server_error");
            assert_eq!(body["error"]["code"], "invalid_tool_call");
        }
    }

    // Case 2: Streaming (`stream: true`) mid-stream error emits status 200 SSE chunk + terminal SSE error.
    let mut job_sse = make_job(
        902,
        "mock-err-model",
        "fast",
        &domain,
        vec![5, 6, 7, 8],
        5,
        ingress,
    );
    job_sse.stream = true;
    job_sse.output_init = b"fail_mid".to_vec();
    submit_job_and_wait_reply(
        &link,
        &mut router_svc,
        &mut [&mut node_p, &mut node_d],
        &mut gw_ep,
        router_addr,
        job_sse,
    );

    let mut sse_head: Option<ResponseHead> = None;
    let mut sse_chunks: Vec<EncodedChunk> = Vec::new();
    let mut sse_ended = false;
    let deadline = Instant::now() + Duration::from_secs(10);
    while !(sse_ended && router_svc.router().active_count() == 0) {
        link.poll();
        router_svc.poll();
        node_p.poll();
        node_d.poll();
        while let Some(ev) = gw_ep.poll() {
            match ev {
                Incoming::StreamOpen(mut rx) => {
                    sse_head = Some(rx.take_head(&RESPONSE_STREAM).unwrap());
                    open_streams.insert(rx.id(), rx);
                }
                Incoming::StreamItem { item, .. } => {
                    sse_chunks.push(item.take(&RESPONSE_STREAM).unwrap());
                }
                Incoming::StreamEnd { stream, result } => {
                    open_streams.remove(&stream);
                    assert!(result.is_ok());
                    sse_ended = true;
                }
                _ => {}
            }
        }
        assert!(Instant::now() < deadline, "timed out on streaming error");
        thread::sleep(Duration::from_millis(2));
    }
    let sse_head = sse_head.expect("streaming head");
    assert_eq!(sse_head.status_code, 200);
    assert!(sse_head.is_stream);
    assert!(
        sse_chunks.len() >= 2,
        "expected content chunk + error chunk"
    );
    assert!(sse_chunks.last().unwrap().is_final);
    let combined: String = sse_chunks
        .iter()
        .map(|c| String::from_utf8_lossy(&c.payload).into_owned())
        .collect();
    assert!(combined.contains("chat.completion.chunk"), "{combined}");
    assert!(combined.contains("\"invalid_tool_call\""), "{combined}");
    assert!(combined.contains("data: [DONE]"), "{combined}");
}

#[test]
fn max_new_tokens_one_pd_sse_completes_cleanly_and_releases_leases() {
    let mock_cfg = MockConfig {
        model_id: "mock-max1-model".into(),
        page_tokens: 4,
        vocab_size: 64,
        max_seqs: 4,
        max_queue_depth: 2,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        ..MockConfig::default()
    };

    let link = Link::new(LinkConfig {
        name: "max1-cluster".into(),
        ..LinkConfig::default()
    })
    .expect("create link");
    let router_ep = link
        .endpoint("router", EndpointOpts::default())
        .expect("router ep");
    let router_addr = router_ep.addr();
    let mut router_svc = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );

    let mut gw_ep = link.endpoint("gw", EndpointOpts::default()).expect("gw ep");
    let ingress = IngressReturn {
        proc_name: link.name().into(),
        ep_id: gw_ep.id().0,
        link_addr: None,
    };

    let mt_pool = make_mt_pool();
    let stream_lane = mt_pool.lane("stream").unwrap();
    let factory: Arc<dyn StreamOutputFactory> = Arc::new(DummyOutputFactory::new(64));

    let domain = Domain::of(&mock_cfg.capabilities());

    let p_fabric = Fabric::new(FabricConfig {
        name: "node-p-max1".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let p_layouts = Arc::new(Layouts::default());
    let p_cache = Arc::new(LocalCache::new(domain.clone()));
    let p_built = build_mock_replica(
        mock_cfg.clone(),
        &p_fabric,
        &p_layouts,
        &p_cache,
        16,
        4,
        ReplicaRole::Prefill,
        None,
        "p0",
    );
    let p_ep = link.endpoint("node-p", EndpointOpts::default()).unwrap();
    let mut node_p = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-p".into(),
            ..NodeMasterConfig::new(router_addr, "loopback:node-p-max1")
        },
        link.clone(),
        p_ep,
        p_fabric,
        p_layouts,
        &mt_pool,
        stream_lane.clone(),
        factory.clone(),
        Vec::new(),
        vec![p_built.spec],
    )
    .unwrap();

    let d_fabric = Fabric::new(FabricConfig {
        name: "node-d-max1".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let d_layouts = Arc::new(Layouts::default());
    let d_cache = Arc::new(LocalCache::new(domain.clone()));
    let d_built = build_mock_replica(
        mock_cfg,
        &d_fabric,
        &d_layouts,
        &d_cache,
        16,
        4,
        ReplicaRole::Decode,
        Some(TierId::new("fast")),
        "d0",
    );
    let d_ep = link.endpoint("node-d", EndpointOpts::default()).unwrap();
    let mut node_d = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-d".into(),
            stream_config: StreamConfig {
                min_tokens: 1,
                flush: Duration::from_millis(5),
                first_token_immediate: true,
                max_retries: 0,
            },
            ..NodeMasterConfig::new(router_addr, "loopback:node-d-max1")
        },
        link.clone(),
        d_ep,
        d_fabric,
        d_layouts,
        &mt_pool,
        stream_lane,
        factory,
        Vec::new(),
        vec![d_built.spec],
    )
    .unwrap();

    register_nodes(&link, &mut router_svc, &mut [&mut node_p, &mut node_d]);

    let job = make_job(
        101,
        "mock-max1-model",
        "fast",
        &domain,
        vec![1, 2, 3, 4, 5, 6],
        1,
        ingress,
    );
    submit_job_and_wait_reply(
        &link,
        &mut router_svc,
        &mut [&mut node_p, &mut node_d],
        &mut gw_ep,
        router_addr,
        job,
    );

    let mut open_streams: HashMap<keel_link::StreamId, StreamRx> = HashMap::new();
    let mut head: Option<ResponseHead> = None;
    let mut chunks: Vec<EncodedChunk> = Vec::new();
    let mut stream_ended = false;
    let deadline = Instant::now() + Duration::from_secs(10);
    while !(stream_ended && router_svc.router().active_count() == 0) {
        link.poll();
        router_svc.poll();
        node_p.poll();
        node_d.poll();

        while let Some(ev) = gw_ep.poll() {
            match ev {
                Incoming::StreamOpen(mut rx) => {
                    head = Some(rx.take_head(&RESPONSE_STREAM).expect("take ResponseHead"));
                    open_streams.insert(rx.id(), rx);
                }
                Incoming::StreamItem { item, .. } => {
                    chunks.push(item.take(&RESPONSE_STREAM).expect("take EncodedChunk"));
                }
                Incoming::StreamEnd { stream, result } => {
                    open_streams.remove(&stream);
                    assert!(result.is_ok(), "stream ended with error: {result:?}");
                    stream_ended = true;
                }
                Incoming::Message(env) => {
                    panic!("unexpected gateway message {:?}", env.method());
                }
                _ => {}
            }
        }

        assert!(
            Instant::now() < deadline,
            "max_new_tokens==1 flow hung (stream_ended={stream_ended}, active={})",
            router_svc.router().active_count()
        );
        thread::sleep(Duration::from_millis(2));
    }

    let head = head.expect("received ResponseHead");
    assert_eq!(head.req_id, ReqId(101));
    assert_eq!(head.status_code, 200);
    assert!(head.is_stream);
    assert!(!chunks.is_empty());
    assert!(chunks.last().unwrap().is_final);

    let sse_text = String::from_utf8(
        chunks
            .into_iter()
            .flat_map(|c| c.payload)
            .collect::<Vec<u8>>(),
    )
    .expect("utf-8 SSE");
    let mut content = String::new();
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
        let val: Value = serde_json::from_str(data).expect("valid JSON frame");
        if let Some(choice) = val["choices"].as_array().and_then(|a| a.first()) {
            if let Some(txt) = choice["delta"]["content"].as_str() {
                content.push_str(txt);
            }
            if !choice["finish_reason"].is_null() {
                saw_finish = true;
            }
        }
        if !val["usage"].is_null() {
            saw_usage = true;
            assert_eq!(val["usage"]["prompt_tokens"], 6);
            assert_eq!(val["usage"]["completion_tokens"], 1);
        }
    }
    assert!(
        !content.is_empty(),
        "expected first token content in SSE:\n{sse_text}"
    );
    assert!(saw_finish, "missing finish_reason in SSE:\n{sse_text}");
    assert!(saw_usage, "missing usage frame in SSE:\n{sse_text}");
    assert!(saw_done, "missing [DONE] sentinel in SSE:\n{sse_text}");
    assert_eq!(router_svc.router().active_count(), 0);
    assert!(node_p.is_drained());
    assert!(node_d.is_drained());
}

#[test]
fn decode_media_rpc_uses_custom_blob_worker_ep() {
    let mock_cfg = MockConfig {
        model_id: "mock-custom-ep-model".into(),
        page_tokens: 4,
        vocab_size: 64,
        max_seqs: 4,
        max_queue_depth: 2,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        ..MockConfig::default()
    };

    let link = Link::new(LinkConfig {
        name: "custom-ep-cluster".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let mut router_svc = RouterEndpoint::new(
        Router::new(hold_decode(default_policy()), RouterConfig::default()),
        link.clone(),
        router_ep,
    );

    let mut gw_ep = link.endpoint("gw", EndpointOpts::default()).unwrap();
    let mut default_pp_ep = link
        .endpoint("default-pp", EndpointOpts::default())
        .unwrap();
    let mut custom_pp_ep = link.endpoint("custom-pp", EndpointOpts::default()).unwrap();
    let ingress = IngressReturn {
        proc_name: link.name().into(),
        ep_id: gw_ep.id().0,
        link_addr: None,
    };

    let mt_pool = make_mt_pool();
    let stream_lane = mt_pool.lane("stream").unwrap();
    let factory: Arc<dyn StreamOutputFactory> = Arc::new(DummyOutputFactory::new(64));

    let fabric = Fabric::new(FabricConfig {
        name: "node-p-custom-ep".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let layouts = Arc::new(Layouts::default());
    let domain = Domain::of(&mock_cfg.capabilities());
    let local_cache = Arc::new(LocalCache::new(domain.clone()));
    let built = build_mock_replica(
        mock_cfg,
        &fabric,
        &layouts,
        &local_cache,
        16,
        4,
        ReplicaRole::Prefill,
        None,
        "p0",
    );

    let p_ep = link.endpoint("node-p", EndpointOpts::default()).unwrap();
    let mut node_p = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-p".into(),
            preprocess_ep: "default-pp".into(),
            ..NodeMasterConfig::new(router_addr, "loopback:node-p-custom-ep")
        },
        link.clone(),
        p_ep,
        fabric,
        layouts,
        &mt_pool,
        stream_lane,
        factory,
        Vec::new(),
        vec![built.spec],
    )
    .unwrap();

    register_nodes(&link, &mut router_svc, &mut [&mut node_p]);
    available_decoder(&mut router_svc);

    let media_id = [0xCDu8; 16];
    let mut job = make_job(
        202,
        "mock-custom-ep-model",
        "fast",
        &domain,
        vec![1, 2, 3, 4, 5, 6],
        4,
        ingress,
    );
    job.media_spans.push(MediaSpanInput {
        start_token: 1,
        end_token: 3,
        media_id,
    });
    job.media_blobs.push(MediaBlobRef {
        worker_proc: link.name().into(),
        worker_ep: "custom-pp".into(),
        worker_link_addr: None,
        blob_id: 888,
        media_id,
        compressed_bytes: 256,
        target_width: 28,
        target_height: 28,
        grid_h: 2,
        grid_w: 2,
    });

    submit_job_and_wait_reply(
        &link,
        &mut router_svc,
        &mut [&mut node_p],
        &mut gw_ep,
        router_addr,
        job,
    );

    let mut saw_custom_rpc = false;
    let deadline = Instant::now() + Duration::from_secs(5);
    while router_svc.router().decode_queue_len() == 0 {
        link.poll();
        router_svc.poll();
        node_p.poll();

        if let Some(ev) = default_pp_ep.poll() {
            panic!("default preprocess_ep should not receive DECODE_MEDIA: {ev:?}");
        }
        while let Some(ev) = custom_pp_ep.poll() {
            if let Incoming::Request(req) = ev
                && req.method() == DECODE_MEDIA.id()
            {
                let (dreq, resp) = req.take(&DECODE_MEDIA).expect("take DECODE_MEDIA");
                assert_eq!(dreq.req_id, ReqId(202));
                assert_eq!(dreq.blob_id, 888);
                saw_custom_rpc = true;
                resp.reply(Ok(DecodeMediaReply {
                    media_id,
                    width: 28,
                    height: 28,
                    grid_h: 2,
                    grid_w: 2,
                    rgb8: vec![9u8; 28 * 28 * 3],
                }))
                .expect("reply DECODE_MEDIA");
            }
        }

        assert!(
            Instant::now() < deadline,
            "timed out waiting for custom worker_ep media prefill"
        );
        thread::sleep(Duration::from_millis(2));
    }

    assert!(
        saw_custom_rpc,
        "NodeMaster should route DECODE_MEDIA to blob.worker_ep"
    );
}

struct BlockingOutputFactory {
    detokenizer: Detokenizer,
    entered: Arc<AtomicBool>,
    release: Arc<AtomicBool>,
}

impl StreamOutputFactory for BlockingOutputFactory {
    fn build_stream(
        &self,
        _model_id: &str,
        _output_init: &[u8],
        stop_strings: Vec<String>,
    ) -> Result<StreamInit, String> {
        self.entered.store(true, Ordering::Release);
        let guard_deadline = Instant::now() + Duration::from_secs(5);
        while !self.release.load(Ordering::Acquire) && Instant::now() < guard_deadline {
            thread::sleep(Duration::from_millis(2));
        }
        Ok(StreamInit {
            parser: Box::new(PlainTextParser::default()),
            detokenizer: self.detokenizer.clone(),
            stop: stop_strings,
        })
    }
}

#[test]
fn cancel_during_async_build_stream_aborts_cleanly_and_releases_leases() {
    let mock_cfg = MockConfig {
        model_id: "mock-cancel-build-model".into(),
        page_tokens: 4,
        vocab_size: 64,
        max_seqs: 4,
        max_queue_depth: 2,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        ..MockConfig::default()
    };

    let link = Link::new(LinkConfig {
        name: "cancel-build-cluster".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let mut router_svc = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );

    let mut gw_ep = link.endpoint("gw", EndpointOpts::default()).unwrap();
    let ingress = IngressReturn {
        proc_name: link.name().into(),
        ep_id: gw_ep.id().0,
        link_addr: None,
    };

    let mt_pool = make_mt_pool();
    let stream_lane = mt_pool.lane("stream").unwrap();
    let domain = Domain::of(&mock_cfg.capabilities());

    let p_fabric = Fabric::new(FabricConfig {
        name: "node-p-cancel-build".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let p_layouts = Arc::new(Layouts::default());
    let p_cache = Arc::new(LocalCache::new(domain.clone()));
    let p_built = build_mock_replica(
        mock_cfg.clone(),
        &p_fabric,
        &p_layouts,
        &p_cache,
        16,
        4,
        ReplicaRole::Prefill,
        None,
        "p0",
    );
    let p_ep = link.endpoint("node-p", EndpointOpts::default()).unwrap();
    let mut node_p = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-p".into(),
            ..NodeMasterConfig::new(router_addr, "loopback:node-p-cancel-build")
        },
        link.clone(),
        p_ep,
        p_fabric,
        p_layouts,
        &mt_pool,
        stream_lane.clone(),
        Arc::new(DummyOutputFactory::new(64)),
        Vec::new(),
        vec![p_built.spec],
    )
    .unwrap();

    let entered = Arc::new(AtomicBool::new(false));
    let release = Arc::new(AtomicBool::new(false));
    let blocking_factory: Arc<dyn StreamOutputFactory> = Arc::new(BlockingOutputFactory {
        detokenizer: synthetic_detokenizer(64),
        entered: entered.clone(),
        release: release.clone(),
    });

    let d_fabric = Fabric::new(FabricConfig {
        name: "node-d-cancel-build".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let d_layouts = Arc::new(Layouts::default());
    let d_cache = Arc::new(LocalCache::new(domain.clone()));
    let d_built = build_mock_replica(
        mock_cfg,
        &d_fabric,
        &d_layouts,
        &d_cache,
        16,
        4,
        ReplicaRole::Decode,
        Some(TierId::new("fast")),
        "d0",
    );
    let d_ep = link.endpoint("node-d", EndpointOpts::default()).unwrap();
    let mut node_d = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-d".into(),
            ..NodeMasterConfig::new(router_addr, "loopback:node-d-cancel-build")
        },
        link.clone(),
        d_ep,
        d_fabric,
        d_layouts,
        &mt_pool,
        stream_lane,
        blocking_factory,
        Vec::new(),
        vec![d_built.spec],
    )
    .unwrap();

    register_nodes(&link, &mut router_svc, &mut [&mut node_p, &mut node_d]);

    let job = make_job(
        301,
        "mock-cancel-build-model",
        "fast",
        &domain,
        vec![1, 2, 3, 4, 5, 6],
        16,
        ingress,
    );
    submit_job_and_wait_reply(
        &link,
        &mut router_svc,
        &mut [&mut node_p, &mut node_d],
        &mut gw_ep,
        router_addr,
        job,
    );

    // Wait until build_stream is actively running on the background pool thread.
    let enter_deadline = Instant::now() + Duration::from_secs(5);
    while !entered.load(Ordering::Acquire) {
        link.poll();
        router_svc.poll();
        node_p.poll();
        node_d.poll();
        assert!(
            Instant::now() < enter_deadline,
            "timed out waiting for async build_stream to start"
        );
        thread::sleep(Duration::from_millis(2));
    }
    assert!(!node_d.is_drained());
    assert_eq!(node_d.active_decode_count(), 1);

    // Cancel while build_stream is still blocked on the worker thread.
    gw_ep
        .send(
            router_addr,
            &CANCEL_JOB,
            CancelJobMsg { req_id: ReqId(301) },
            SendOpts {
                prio: Prio::Urgent,
                flush: Flush::Now,
            },
        )
        .expect("send CANCEL_JOB");

    let cancel_deadline = Instant::now() + Duration::from_secs(5);
    while router_svc.router().active_count() > 0 {
        link.poll();
        router_svc.poll();
        node_p.poll();
        node_d.poll();
        assert!(
            Instant::now() < cancel_deadline,
            "router lease was not released while build_stream was still blocked"
        );
        thread::sleep(Duration::from_millis(2));
    }

    // Release the background worker and ensure its late completion is discarded without opening a stream.
    release.store(true, Ordering::Release);
    let settle_until = Instant::now() + Duration::from_millis(50);
    while Instant::now() < settle_until {
        link.poll();
        router_svc.poll();
        node_p.poll();
        node_d.poll();
        while let Some(ev) = gw_ep.poll() {
            if matches!(ev, Incoming::StreamOpen(_)) {
                panic!("cancelled decode build must not open RESPONSE_STREAM");
            }
        }
        thread::sleep(Duration::from_millis(2));
    }

    assert_eq!(router_svc.router().active_count(), 0);
    assert_eq!(node_d.active_decode_count(), 0);
    assert!(node_p.is_drained());
    assert!(node_d.is_drained());
}

#[test]
fn drain_all_rejects_new_work_and_reports_is_drained_after_completion() {
    let mock_cfg = MockConfig {
        model_id: "mock-drain-model".into(),
        page_tokens: 4,
        vocab_size: 64,
        max_seqs: 4,
        max_queue_depth: 1,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        ..MockConfig::default()
    };

    let link = Link::new(LinkConfig {
        name: "drain-cluster".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let mut router_svc = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );

    let mut gw_ep = link.endpoint("gw", EndpointOpts::default()).unwrap();
    let ingress = IngressReturn {
        proc_name: link.name().into(),
        ep_id: gw_ep.id().0,
        link_addr: None,
    };

    let mt_pool = make_mt_pool();
    let stream_lane = mt_pool.lane("stream").unwrap();
    let factory: Arc<dyn StreamOutputFactory> = Arc::new(DummyOutputFactory::new(64));
    let domain = Domain::of(&mock_cfg.capabilities());

    let p_fabric = Fabric::new(FabricConfig {
        name: "node-p-drain".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let p_layouts = Arc::new(Layouts::default());
    let p_cache = Arc::new(LocalCache::new(domain.clone()));
    let p_built = build_mock_replica(
        mock_cfg.clone(),
        &p_fabric,
        &p_layouts,
        &p_cache,
        32,
        4,
        ReplicaRole::Prefill,
        None,
        "p0",
    );
    let p_ep = link.endpoint("node-p", EndpointOpts::default()).unwrap();
    let mut node_p = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-p".into(),
            ..NodeMasterConfig::new(router_addr, "loopback:node-p-drain")
        },
        link.clone(),
        p_ep,
        p_fabric,
        p_layouts,
        &mt_pool,
        stream_lane.clone(),
        factory.clone(),
        Vec::new(),
        vec![p_built.spec],
    )
    .unwrap();

    let d_fabric = Fabric::new(FabricConfig {
        name: "node-d-drain".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let d_layouts = Arc::new(Layouts::default());
    let d_cache = Arc::new(LocalCache::new(domain.clone()));
    let d_built = build_mock_replica(
        mock_cfg,
        &d_fabric,
        &d_layouts,
        &d_cache,
        32,
        4,
        ReplicaRole::Decode,
        Some(TierId::new("fast")),
        "d0",
    );
    let d_ep = link.endpoint("node-d", EndpointOpts::default()).unwrap();
    let mut node_d = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-d".into(),
            stream_config: StreamConfig {
                min_tokens: 1,
                flush: Duration::from_millis(5),
                first_token_immediate: true,
                max_retries: 0,
            },
            ..NodeMasterConfig::new(router_addr, "loopback:node-d-drain")
        },
        link.clone(),
        d_ep,
        d_fabric,
        d_layouts,
        &mt_pool,
        stream_lane,
        factory,
        Vec::new(),
        vec![d_built.spec],
    )
    .unwrap();

    register_nodes(&link, &mut router_svc, &mut [&mut node_p, &mut node_d]);
    assert!(node_p.is_drained());
    assert!(node_d.is_drained());

    // Start an in-flight decode request with enough tokens that draining starts mid-stream.
    let job1 = make_job(
        401,
        "mock-drain-model",
        "fast",
        &domain,
        vec![1, 2, 3, 4, 5, 6],
        64,
        ingress.clone(),
    );
    submit_job_and_wait_reply(
        &link,
        &mut router_svc,
        &mut [&mut node_p, &mut node_d],
        &mut gw_ep,
        router_addr,
        job1,
    );

    let mut open_streams: HashMap<keel_link::StreamId, StreamRx> = HashMap::new();
    let mut saw_job1_open = false;
    let mut job1_ended = false;
    let start_deadline = Instant::now() + Duration::from_secs(5);
    while !saw_job1_open {
        link.poll();
        router_svc.poll();
        node_p.poll();
        node_d.poll();
        while let Some(ev) = gw_ep.poll() {
            match ev {
                Incoming::StreamOpen(mut rx) => {
                    let head = rx.take_head(&RESPONSE_STREAM).unwrap();
                    assert_eq!(head.req_id, ReqId(401));
                    open_streams.insert(rx.id(), rx);
                    saw_job1_open = true;
                }
                Incoming::StreamItem { item, .. } => {
                    let _ = item.take(&RESPONSE_STREAM).unwrap();
                }
                Incoming::StreamEnd { stream, result } => {
                    open_streams.remove(&stream);
                    assert!(result.is_ok());
                    job1_ended = true;
                }
                _ => {}
            }
        }
        assert!(
            Instant::now() < start_deadline,
            "timed out waiting for decode stream to open"
        );
        thread::sleep(Duration::from_millis(1));
    }

    // Begin draining both nodes while job1 is admitted and actively streaming on node_d.
    // Immediate heartbeats notify Router so new work is not dispatched to draining replicas.
    node_p.drain_all();
    node_d.drain_all();
    assert!(
        !job1_ended,
        "expected job1 to still be streaming when drain starts"
    );
    assert!(!node_d.is_drained());

    // Submit a new job while all replicas are draining; Router keeps it queued rather than
    // sending it to a draining replica, while in-flight job1 completes cleanly.
    let job2 = make_job(
        402,
        "mock-drain-model",
        "fast",
        &domain,
        vec![7, 8, 9, 10],
        4,
        ingress,
    );
    submit_job_and_wait_reply(
        &link,
        &mut router_svc,
        &mut [&mut node_p, &mut node_d],
        &mut gw_ep,
        router_addr,
        job2,
    );

    let finish_deadline = Instant::now() + Duration::from_secs(10);
    while !(job1_ended && router_svc.router().active_count() == 0) {
        link.poll();
        router_svc.poll();
        node_p.poll();
        node_d.poll();
        while let Some(ev) = gw_ep.poll() {
            match ev {
                Incoming::StreamOpen(mut rx) => {
                    let head = rx.take_head(&RESPONSE_STREAM).unwrap();
                    assert_eq!(head.req_id, ReqId(401));
                    open_streams.insert(rx.id(), rx);
                }
                Incoming::StreamItem { item, .. } => {
                    let _ = item.take(&RESPONSE_STREAM).unwrap();
                }
                Incoming::StreamEnd { stream, result } => {
                    open_streams.remove(&stream);
                    assert!(result.is_ok());
                    job1_ended = true;
                }
                Incoming::Message(env) if env.method() == JOB_FAILED.id() => {
                    panic!("draining replica must not fail newly queued job2");
                }
                _ => {}
            }
        }
        assert!(
            Instant::now() < finish_deadline,
            "timed out waiting for drain completion (job1_ended={job1_ended}, active={})",
            router_svc.router().active_count()
        );
        thread::sleep(Duration::from_millis(2));
    }

    assert_eq!(router_svc.router().cluster().prefill_replicas().count(), 0);
    assert_eq!(
        router_svc
            .router()
            .cluster()
            .decode_replicas_in_tier(&TierId::new("fast"))
            .count(),
        0
    );
    assert_eq!(router_svc.router().prefill_queue_len(), 1);
    assert!(node_p.is_drained());
    assert!(node_d.is_drained());
}

#[test]
fn reregister_migrates_layouts_and_rebinds_global_regions() {
    let mock_cfg = MockConfig {
        model_id: "mock-rereg-model".into(),
        page_tokens: 4,
        vocab_size: 64,
        max_seqs: 4,
        max_queue_depth: 2,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        ..MockConfig::default()
    };

    let link = Link::new(LinkConfig {
        name: "rereg-cluster".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let mut router_svc = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );

    let mt_pool = make_mt_pool();
    let stream_lane = mt_pool.lane("stream").unwrap();
    let factory: Arc<dyn StreamOutputFactory> = Arc::new(DummyOutputFactory::new(64));

    let fabric = Fabric::new(FabricConfig {
        name: "node-p-rereg".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let layouts = Arc::new(Layouts::default());
    let caps = mock_cfg.capabilities();
    let domain = Domain::of(&caps);
    let cache_domain = CacheDomain::from_capabilities(&caps);
    let local_cache = Arc::new(LocalCache::new(domain.clone()));

    let host_pool = HostPool::alloc_with_config(
        &fabric,
        local_cache.as_ref(),
        &layouts,
        &caps,
        &HostPoolConfig {
            slots: 8,
            handoff_staging_slots: 0,
            opts: HostOpts::default(),
            align: 64,
            next_pool: None,
        },
    )
    .expect("alloc HostPool");
    let host_local_rid = host_pool.regions()[0].1;

    let built = build_mock_replica(
        mock_cfg,
        &fabric,
        &layouts,
        &local_cache,
        16,
        4,
        ReplicaRole::Prefill,
        None,
        "p0",
    );
    let replica_local_rid = built.spec.replica.kv_pool().workspace().regions[0];

    // A second directory reuses the same numeric host and workspace IDs.
    // Its two-rank geometry must survive both registration cycles intact.
    let cfg2 = MockConfig {
        model_id: "mock-rereg-model".into(),
        page_tokens: 8,
        ranks: 2,
        vocab_size: 64,
        has_boundary: false,
        support_spec: false,
        ..Default::default()
    };
    let caps2 = cfg2.capabilities();
    let domain2 = Domain::of(&caps2);
    let cache2 = Arc::new(LocalCache::new(domain2.clone()));
    let host2 = HostPool::alloc(
        &fabric,
        cache2.as_ref(),
        &layouts,
        &caps2,
        8,
        Default::default(),
        64,
    )
    .unwrap();
    let host2_id = host2.regions()[0].1;
    assert_ne!(host_local_rid, host2_id);
    let built2 = build_mock_replica(
        cfg2,
        &fabric,
        &layouts,
        &cache2,
        16,
        4,
        ReplicaRole::Prefill,
        None,
        "p1",
    );
    let replica2_id = built2.spec.replica.kv_pool().layout_regions()[0];
    assert_ne!(replica_local_rid, replica2_id);
    assert_eq!(
        replica_local_rid,
        built2.spec.replica.kv_pool().workspace().regions[0]
    );

    let p_ep = link.endpoint("node-p", EndpointOpts::default()).unwrap();
    let mut node_p = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-p".into(),
            ..NodeMasterConfig::new(router_addr, "loopback:node-p-rereg")
        },
        link.clone(),
        p_ep,
        fabric,
        layouts,
        &mt_pool,
        stream_lane,
        factory,
        vec![
            HostPoolAttachment {
                pool: host_pool,
                tier: CacheTier::HostLocal,
                domain: cache_domain,
                slots_per_kind: vec![(KindId(0), 8)],
                handoff_staging_slots: 0,
                scope: keel_router::StorageScope::Local,
            },
            HostPoolAttachment {
                pool: host2,
                tier: CacheTier::HostLocal,
                domain: domain2,
                slots_per_kind: vec![(KindId(0), 8)],
                handoff_staging_slots: 0,
                scope: keel_router::StorageScope::Local,
            },
        ],
        vec![built.spec, built2.spec],
    )
    .unwrap();

    register_nodes(&link, &mut router_svc, &mut [&mut node_p]);
    let check_layouts = |node: &NodeMaster| {
        for (id, expected) in [
            (host_local_rid, 1),
            (replica_local_rid, 1),
            (host2_id, 2),
            (replica2_id, 2),
        ] {
            let global = node.local_to_global_region(id).unwrap();
            assert_eq!(
                node.layouts()
                    .ranks(keel_engine::RegionId(global.0))
                    .unwrap()
                    .len(),
                expected
            );
        }
    };
    check_layouts(&node_p);
    let old_node_id = node_p.node_id().expect("initial node_id");
    let old_host_global = node_p
        .local_to_global_region(host_local_rid)
        .expect("initial host global region");
    let old_rep_global = node_p
        .local_to_global_region(replica_local_rid)
        .expect("initial replica global region");
    assert!(
        node_p
            .layouts()
            .ranks(keel_engine::RegionId(old_host_global.0))
            .is_some()
    );
    assert!(
        node_p
            .layouts()
            .ranks(keel_engine::RegionId(old_rep_global.0))
            .is_some()
    );

    node_p.reregister().expect("start reregister");
    let deadline = Instant::now() + Duration::from_secs(5);
    while node_p.node_id() == Some(old_node_id) {
        link.poll();
        router_svc.poll();
        node_p.poll();
        if let Some(err) = node_p.registration_error() {
            panic!("reregister failed: {err}");
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for reregister"
        );
        thread::sleep(Duration::from_millis(2));
    }

    let new_node_id = node_p.node_id().expect("new node_id");
    let new_host_global = node_p
        .local_to_global_region(host_local_rid)
        .expect("migrated host global region");
    let new_rep_global = node_p
        .local_to_global_region(replica_local_rid)
        .expect("migrated replica global region");
    assert_ne!(new_node_id, old_node_id);
    assert_ne!(new_host_global, old_host_global);
    assert_ne!(new_rep_global, old_rep_global);
    assert!(
        node_p
            .layouts()
            .ranks(keel_engine::RegionId(old_host_global.0))
            .is_none()
    );
    assert!(
        node_p
            .layouts()
            .ranks(keel_engine::RegionId(old_rep_global.0))
            .is_none()
    );
    assert!(
        node_p
            .layouts()
            .ranks(keel_engine::RegionId(new_host_global.0))
            .is_some()
    );
    assert!(
        node_p
            .layouts()
            .ranks(keel_engine::RegionId(new_rep_global.0))
            .is_some()
    );
    check_layouts(&node_p);
    assert!(!node_p.needs_reregister());
}

#[test]
fn reregister_clears_inflight_decode_and_outbound_streams_to_drained() {
    let mock_cfg = MockConfig {
        model_id: "mock-rereg-clear-model".into(),
        page_tokens: 4,
        vocab_size: 64,
        max_seqs: 4,
        max_queue_depth: 1,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        ..MockConfig::default()
    };

    let link = Link::new(LinkConfig {
        name: "rereg-clear-cluster".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let mut router_svc = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );

    let mut gw_ep = link.endpoint("gw", EndpointOpts::default()).unwrap();
    let ingress = IngressReturn {
        proc_name: link.name().into(),
        ep_id: gw_ep.id().0,
        link_addr: None,
    };

    let mt_pool = make_mt_pool();
    let stream_lane = mt_pool.lane("stream").unwrap();
    let factory: Arc<dyn StreamOutputFactory> = Arc::new(DummyOutputFactory::new(64));
    let domain = Domain::of(&mock_cfg.capabilities());

    let p_fabric = Fabric::new(FabricConfig {
        name: "node-p-rereg-clear".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let p_layouts = Arc::new(Layouts::default());
    let p_cache = Arc::new(LocalCache::new(domain.clone()));
    let p_built = build_mock_replica(
        mock_cfg.clone(),
        &p_fabric,
        &p_layouts,
        &p_cache,
        32,
        4,
        ReplicaRole::Prefill,
        None,
        "p0",
    );
    let p_ep = link.endpoint("node-p", EndpointOpts::default()).unwrap();
    let mut node_p = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-p".into(),
            ..NodeMasterConfig::new(router_addr, "loopback:node-p-rereg-clear")
        },
        link.clone(),
        p_ep,
        p_fabric,
        p_layouts,
        &mt_pool,
        stream_lane.clone(),
        factory.clone(),
        Vec::new(),
        vec![p_built.spec],
    )
    .unwrap();

    let d_fabric = Fabric::new(FabricConfig {
        name: "node-d-rereg-clear".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let d_layouts = Arc::new(Layouts::default());
    let d_cache = Arc::new(LocalCache::new(domain.clone()));
    let d_built = build_mock_replica(
        mock_cfg,
        &d_fabric,
        &d_layouts,
        &d_cache,
        32,
        4,
        ReplicaRole::Decode,
        Some(TierId::new("fast")),
        "d0",
    );
    let d_ep = link.endpoint("node-d", EndpointOpts::default()).unwrap();
    let mut node_d = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-d".into(),
            stream_config: StreamConfig {
                min_tokens: 1,
                flush: Duration::from_millis(5),
                first_token_immediate: true,
                max_retries: 0,
            },
            ..NodeMasterConfig::new(router_addr, "loopback:node-d-rereg-clear")
        },
        link.clone(),
        d_ep,
        d_fabric,
        d_layouts,
        &mt_pool,
        stream_lane,
        factory,
        Vec::new(),
        vec![d_built.spec],
    )
    .unwrap();

    register_nodes(&link, &mut router_svc, &mut [&mut node_p, &mut node_d]);
    let old_d_node_id = node_d.node_id().expect("initial decode node_id");

    // Start a long-running decode job so node_d holds active decode and an open outbound stream.
    let job = make_job(
        501,
        "mock-rereg-clear-model",
        "fast",
        &domain,
        vec![1, 2, 3, 4, 5, 6],
        200,
        ingress,
    );
    submit_job_and_wait_reply(
        &link,
        &mut router_svc,
        &mut [&mut node_p, &mut node_d],
        &mut gw_ep,
        router_addr,
        job,
    );

    let mut open_streams: HashMap<keel_link::StreamId, StreamRx> = HashMap::new();
    let open_deadline = Instant::now() + Duration::from_secs(5);
    while open_streams.is_empty() {
        link.poll();
        router_svc.poll();
        node_p.poll();
        node_d.poll();
        while let Some(ev) = gw_ep.poll() {
            if let Incoming::StreamOpen(mut rx) = ev {
                let head = rx.take_head(&RESPONSE_STREAM).unwrap();
                assert_eq!(head.req_id, ReqId(501));
                open_streams.insert(rx.id(), rx);
            }
        }
        assert!(Instant::now() < open_deadline, "decode stream did not open");
        thread::sleep(Duration::from_millis(1));
    }

    assert!(!node_d.is_drained());
    assert_eq!(node_d.active_decode_count(), 1);

    // Re-register decode node while decode + outbound stream are active.
    assert!(node_d.reregister().expect("start reregister").is_none());
    assert!(!node_d.is_registered());
    assert!(!node_d.is_drained());
    let rereg_deadline = Instant::now() + Duration::from_secs(5);
    let mut saw_stream_end = false;
    while node_d.node_id() == Some(old_d_node_id) {
        link.poll();
        router_svc.poll();
        node_d.poll();
        while let Some(ev) = gw_ep.poll() {
            if let Incoming::StreamEnd { stream, .. } = ev {
                open_streams.remove(&stream);
                saw_stream_end = true;
            }
        }
        if let Some(err) = node_d.registration_error() {
            panic!("reregister failed: {err}");
        }
        assert!(Instant::now() < rereg_deadline, "reregister timed out");
        thread::sleep(Duration::from_millis(1));
    }

    assert_ne!(node_d.node_id(), Some(old_d_node_id));
    assert_eq!(node_d.active_decode_count(), 0);
    assert!(
        node_d.is_drained(),
        "apply_reregistration must clear in-flight decodes and outbound_streams"
    );

    // Gateway should observe the old outbound stream closing cleanly after drop.
    let end_deadline = Instant::now() + Duration::from_secs(2);
    while !saw_stream_end {
        link.poll();
        while let Some(ev) = gw_ep.poll() {
            if let Incoming::StreamEnd { stream, .. } = ev {
                open_streams.remove(&stream);
                saw_stream_end = true;
            }
        }
        assert!(Instant::now() < end_deadline, "old stream did not close");
        thread::sleep(Duration::from_millis(1));
    }

    node_p.shutdown(false);
    node_d.shutdown(false);
}

struct BuildErrorOutputFactory {
    error_message: String,
}

impl StreamOutputFactory for BuildErrorOutputFactory {
    fn build_stream(
        &self,
        _model_id: &str,
        _output_init: &[u8],
        _stop_strings: Vec<String>,
    ) -> Result<StreamInit, String> {
        Err(self.error_message.clone())
    }
}

#[test]
fn decode_admission_failure_propagates_real_error_in_kv_loaded() {
    let mock_cfg = MockConfig {
        model_id: "mock-schema-err-model".into(),
        page_tokens: 4,
        vocab_size: 64,
        max_seqs: 4,
        max_queue_depth: 2,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        ..MockConfig::default()
    };

    let link = Link::new(LinkConfig {
        name: "schema-err-cluster".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let mut router_svc = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );

    let mut gw_ep = link.endpoint("gw", EndpointOpts::default()).unwrap();
    let ingress = IngressReturn {
        proc_name: link.name().into(),
        ep_id: gw_ep.id().0,
        link_addr: None,
    };

    let mt_pool = make_mt_pool();
    let stream_lane = mt_pool.lane("stream").unwrap();
    let domain = Domain::of(&mock_cfg.capabilities());

    let p_fabric = Fabric::new(FabricConfig {
        name: "node-p-schema-err".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let p_layouts = Arc::new(Layouts::default());
    let p_cache = Arc::new(LocalCache::new(domain.clone()));
    let p_built = build_mock_replica(
        mock_cfg.clone(),
        &p_fabric,
        &p_layouts,
        &p_cache,
        16,
        4,
        ReplicaRole::Prefill,
        None,
        "p0",
    );
    let p_ep = link.endpoint("node-p", EndpointOpts::default()).unwrap();
    let mut node_p = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-p".into(),
            ..NodeMasterConfig::new(router_addr, "loopback:node-p-schema-err")
        },
        link.clone(),
        p_ep,
        p_fabric,
        p_layouts,
        &mt_pool,
        stream_lane.clone(),
        Arc::new(DummyOutputFactory::new(64)),
        Vec::new(),
        vec![p_built.spec],
    )
    .unwrap();

    let expected_err = "invalid tool JSON schema: missing required field 'parameters'";
    let d_fabric = Fabric::new(FabricConfig {
        name: "node-d-schema-err".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let d_layouts = Arc::new(Layouts::default());
    let d_cache = Arc::new(LocalCache::new(domain.clone()));
    let d_built = build_mock_replica(
        mock_cfg,
        &d_fabric,
        &d_layouts,
        &d_cache,
        16,
        4,
        ReplicaRole::Decode,
        Some(TierId::new("fast")),
        "d0",
    );
    let d_ep = link.endpoint("node-d", EndpointOpts::default()).unwrap();
    let mut node_d = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-d".into(),
            ..NodeMasterConfig::new(router_addr, "loopback:node-d-schema-err")
        },
        link.clone(),
        d_ep,
        d_fabric,
        d_layouts,
        &mt_pool,
        stream_lane,
        Arc::new(BuildErrorOutputFactory {
            error_message: expected_err.into(),
        }),
        Vec::new(),
        vec![d_built.spec],
    )
    .unwrap();

    register_nodes(&link, &mut router_svc, &mut [&mut node_p, &mut node_d]);

    let job = make_job(
        601,
        "mock-schema-err-model",
        "fast",
        &domain,
        vec![1, 2, 3, 4, 5, 6],
        4,
        ingress,
    );
    submit_job_and_wait_reply(
        &link,
        &mut router_svc,
        &mut [&mut node_p, &mut node_d],
        &mut gw_ep,
        router_addr,
        job,
    );

    let mut failed_msg = None;
    let deadline = Instant::now() + Duration::from_secs(5);
    while failed_msg.is_none() || router_svc.router().active_count() > 0 {
        link.poll();
        router_svc.poll();
        node_p.poll();
        node_d.poll();
        while let Some(ev) = gw_ep.poll() {
            if let Incoming::Message(env) = ev
                && env.method() == JOB_FAILED.id()
            {
                failed_msg = Some(env.take(&JOB_FAILED).expect("decode JobFailedMsg"));
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for JOB_FAILED"
        );
        thread::sleep(Duration::from_millis(2));
    }

    let failed = failed_msg.expect("expected JOB_FAILED message");
    assert_eq!(failed.req_id, ReqId(601));
    assert!(
        failed.error.message.contains(expected_err),
        "expected real admission error in JOB_FAILED, got: {:?}",
        failed.error
    );
    assert!(node_d.is_drained());
}

#[test]
fn start_register_or_defer_completes_after_tcp_connect() {
    let mock_cfg = MockConfig {
        model_id: "mock-defer-reg-model".into(),
        page_tokens: 4,
        vocab_size: 64,
        max_seqs: 4,
        max_queue_depth: 2,
        has_boundary: false,
        has_handoff: false,
        support_spec: false,
        ..MockConfig::default()
    };

    let router_link = Link::new(LinkConfig {
        name: "router-proc-defer".into(),
        listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
        ..LinkConfig::default()
    })
    .expect("create router TCP link");
    let router_listen_addr = router_link.local_addr().expect("router local_addr");
    let router_ep = router_link
        .endpoint("router", EndpointOpts::default())
        .expect("router ep");
    let mut router_svc = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        router_link.clone(),
        router_ep,
    );

    let node_link = Link::new(LinkConfig {
        name: "node-proc-defer".into(),
        listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
        ..LinkConfig::default()
    })
    .expect("create node TCP link");
    let node_link_addr = node_link.local_addr().expect("node local_addr").to_string();
    let router_peer = node_link
        .dial(DialSpec {
            name: "router-proc-defer".into(),
            addr: router_listen_addr,
            retry: Retry::Backoff {
                initial: Duration::from_millis(20),
                max: Duration::from_millis(200),
                attempts: None,
            },
        })
        .expect("dial router");
    let router_addr = Addr {
        peer: router_peer,
        ep: EpId::of("router"),
    };

    let mt_pool = make_mt_pool();
    let stream_lane = mt_pool.lane("stream").unwrap();
    let domain = Domain::of(&mock_cfg.capabilities());

    let fabric = Fabric::new(FabricConfig {
        name: "node-defer-reg".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let layouts = Arc::new(Layouts::default());
    let local_cache = Arc::new(LocalCache::new(domain));
    let built = build_mock_replica(
        mock_cfg,
        &fabric,
        &layouts,
        &local_cache,
        16,
        0,
        ReplicaRole::Prefill,
        None,
        "p0",
    );

    let node_ep = node_link
        .endpoint("node-p", EndpointOpts::default())
        .expect("node ep");
    let mut node = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-p".into(),
            link_addr: Some(node_link_addr.clone()),
            ..NodeMasterConfig::new(router_addr, "loopback:node-defer-reg")
        },
        node_link.clone(),
        node_ep,
        fabric,
        layouts,
        &mt_pool,
        stream_lane,
        Arc::new(DummyOutputFactory::new(64)),
        Vec::new(),
        vec![built.spec],
    )
    .expect("create node");

    // Calling start_register_or_defer before the TCP handshake completes must defer instead of failing.
    node.start_register_or_defer()
        .expect("start_register_or_defer should defer on NoRoute");
    assert!(!node.is_registered());
    assert!(node.needs_reregister());

    let deadline = Instant::now() + Duration::from_secs(5);
    while !node.is_registered() {
        router_link.poll();
        node_link.poll();
        router_svc.poll();
        node.poll();
        if let Some(err) = node.registration_error() {
            panic!("deferred registration failed: {err}");
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for auto-registration after TCP connect"
        );
        thread::sleep(Duration::from_millis(2));
    }

    assert!(!node.needs_reregister());
    let node_id = node.node_id().expect("assigned NodeId");
    let registered = router_svc
        .router()
        .cluster()
        .node(node_id)
        .expect("node in cluster registry");
    assert_eq!(
        registered.link_addr.as_deref(),
        Some(node_link_addr.as_str())
    );

    node.shutdown(false);
}

#[test]
fn cross_link_tcp_auto_dial_from_ingress_link_addr_delivers_response_stream() {
    let mock_cfg = MockConfig {
        model_id: "mock-tcp-dial-model".into(),
        page_tokens: 4,
        vocab_size: 64,
        max_seqs: 4,
        max_queue_depth: 2,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        ..MockConfig::default()
    };

    let router_link = Link::new(LinkConfig {
        name: "router-tcp-proc".into(),
        listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
        ..LinkConfig::default()
    })
    .expect("router link");
    let router_listen_addr = router_link.local_addr().expect("router local_addr");
    let router_ep = router_link
        .endpoint("router", EndpointOpts::default())
        .expect("router ep");
    let mut router_svc = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        router_link.clone(),
        router_ep,
    );

    // Gateway listens on its own TCP port and dials Router only; Decode node has never dialed Gateway.
    let gw_link = Link::new(LinkConfig {
        name: "gw-tcp-proc".into(),
        listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
        ..LinkConfig::default()
    })
    .expect("gw link");
    let gw_link_addr = gw_link.local_addr().expect("gw local_addr").to_string();
    let gw_router_peer = gw_link
        .dial(DialSpec {
            name: "router-tcp-proc".into(),
            addr: router_listen_addr.clone(),
            retry: Retry::Backoff {
                initial: Duration::from_millis(20),
                max: Duration::from_millis(200),
                attempts: None,
            },
        })
        .expect("gw dial router");
    let gw_router_addr = Addr {
        peer: gw_router_peer,
        ep: EpId::of("router"),
    };
    let mut gw_ep = gw_link
        .endpoint("gw", EndpointOpts::default())
        .expect("gw ep");
    let mut pp_ep = gw_link
        .endpoint("preprocess", EndpointOpts::default())
        .expect("preprocess ep");
    let ingress = IngressReturn {
        proc_name: gw_link.name().into(),
        ep_id: gw_ep.id().0,
        link_addr: Some(gw_link_addr.clone()),
    };

    let mt_pool = make_mt_pool();
    let stream_lane = mt_pool.lane("stream").unwrap();
    let factory: Arc<dyn StreamOutputFactory> = Arc::new(DummyOutputFactory::new(64));
    let domain = Domain::of(&mock_cfg.capabilities());

    // Prefill node on its own Link, dialing Router only (not gw_link).
    let p_link = Link::new(LinkConfig {
        name: "node-p-tcp-proc".into(),
        ..LinkConfig::default()
    })
    .expect("p link");
    let p_router_peer = p_link
        .dial(DialSpec {
            name: "router-tcp-proc".into(),
            addr: router_listen_addr.clone(),
            retry: Retry::Backoff {
                initial: Duration::from_millis(20),
                max: Duration::from_millis(200),
                attempts: None,
            },
        })
        .expect("p dial router");
    let p_router_addr = Addr {
        peer: p_router_peer,
        ep: EpId::of("router"),
    };
    let p_fabric = Fabric::new(FabricConfig {
        name: "tcp-p-fab".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let p_layouts = Arc::new(Layouts::default());
    let p_cache = Arc::new(LocalCache::new(domain.clone()));
    let p_built = build_mock_replica(
        mock_cfg.clone(),
        &p_fabric,
        &p_layouts,
        &p_cache,
        16,
        4,
        ReplicaRole::Prefill,
        None,
        "p0",
    );
    let p_ep = p_link
        .endpoint("node-p", EndpointOpts::default())
        .expect("p ep");
    let mut node_p = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-p".into(),
            preprocess_ep: "preprocess".into(),
            ..NodeMasterConfig::new(p_router_addr, "loopback:tcp-p-fab")
        },
        p_link.clone(),
        p_ep,
        p_fabric,
        p_layouts,
        &mt_pool,
        stream_lane.clone(),
        factory.clone(),
        Vec::new(),
        vec![p_built.spec],
    )
    .expect("create node_p");

    // Decode node on its own Link, dialing Router only (not gw_link).
    let d_link = Link::new(LinkConfig {
        name: "node-d-tcp-proc".into(),
        ..LinkConfig::default()
    })
    .expect("d link");
    let d_router_peer = d_link
        .dial(DialSpec {
            name: "router-tcp-proc".into(),
            addr: router_listen_addr,
            retry: Retry::Backoff {
                initial: Duration::from_millis(20),
                max: Duration::from_millis(200),
                attempts: None,
            },
        })
        .expect("d dial router");
    let d_router_addr = Addr {
        peer: d_router_peer,
        ep: EpId::of("router"),
    };
    let d_fabric = Fabric::new(FabricConfig {
        name: "tcp-d-fab".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let d_layouts = Arc::new(Layouts::default());
    let d_cache = Arc::new(LocalCache::new(domain.clone()));
    let d_built = build_mock_replica(
        mock_cfg,
        &d_fabric,
        &d_layouts,
        &d_cache,
        16,
        4,
        ReplicaRole::Decode,
        Some(TierId::new("fast")),
        "d0",
    );
    let d_ep = d_link
        .endpoint("node-d", EndpointOpts::default())
        .expect("d ep");
    let mut node_d = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-d".into(),
            stream_config: StreamConfig {
                min_tokens: 1,
                flush: Duration::from_millis(5),
                first_token_immediate: true,
                max_retries: 0,
            },
            ..NodeMasterConfig::new(d_router_addr, "loopback:tcp-d-fab")
        },
        d_link.clone(),
        d_ep,
        d_fabric,
        d_layouts,
        &mt_pool,
        stream_lane,
        factory,
        Vec::new(),
        vec![d_built.spec],
    )
    .expect("create node_d");

    // Register both nodes via start_register_or_defer and wait for gateway->router TCP link as well.
    node_p.start_register_or_defer().expect("defer p register");
    node_d.start_register_or_defer().expect("defer d register");
    let reg_deadline = Instant::now() + Duration::from_secs(5);
    while !(node_p.is_registered()
        && node_d.is_registered()
        && gw_link.session(gw_router_peer).is_some())
    {
        router_link.poll();
        gw_link.poll();
        p_link.poll();
        d_link.poll();
        router_svc.poll();
        node_p.poll();
        node_d.poll();
        assert!(
            Instant::now() < reg_deadline,
            "timed out connecting TCP cluster"
        );
        thread::sleep(Duration::from_millis(2));
    }

    // Confirm neither Prefill nor Decode has an existing session to Gateway before job submission.
    assert!(p_link.session(p_link.peer(gw_link.name())).is_none());
    assert!(d_link.session(d_link.peer(gw_link.name())).is_none());

    let media_id = [0x5Au8; 16];
    let mut job = make_job(
        701,
        "mock-tcp-dial-model",
        "fast",
        &domain,
        vec![1, 2, 3, 4, 5, 6],
        4,
        ingress,
    );
    job.media_spans.push(MediaSpanInput {
        start_token: 1,
        end_token: 3,
        media_id,
    });
    let salt = KeySalt::new(&domain, &job.tenant);
    let mut media_keys = Vec::new();
    page_keys(
        &salt,
        &job.tokens,
        &[keel_engine::MediaInput {
            span: (1, 3),
            digest: media_id,
        }],
        &mut media_keys,
    );
    job.page_keys = media_keys.into_iter().map(|k| PageKey(k.0)).collect();
    job.media_blobs.push(MediaBlobRef {
        worker_proc: gw_link.name().into(),
        worker_ep: "preprocess".into(),
        worker_link_addr: Some(gw_link_addr),
        blob_id: 909,
        media_id,
        compressed_bytes: 128,
        target_width: 28,
        target_height: 28,
        grid_h: 2,
        grid_w: 2,
    });

    let submit_deadline = Instant::now() + Duration::from_secs(5);
    let submit_call = gw_ep
        .call(
            gw_router_addr,
            &SUBMIT_JOB,
            job,
            CallOpts {
                prio: Prio::Normal,
                flush: Flush::Now,
                deadline: Some(submit_deadline),
            },
        )
        .expect("SUBMIT_JOB over TCP");

    let mut submit_acked = false;
    let mut saw_decode_media = false;
    let mut open_streams: HashMap<keel_link::StreamId, StreamRx> = HashMap::new();
    let mut head: Option<ResponseHead> = None;
    let mut chunks: Vec<EncodedChunk> = Vec::new();
    let mut stream_ended = false;

    let flow_deadline = Instant::now() + Duration::from_secs(10);
    while !(submit_acked && stream_ended && router_svc.router().active_count() == 0) {
        router_link.poll();
        gw_link.poll();
        p_link.poll();
        d_link.poll();
        router_svc.poll();
        node_p.poll();
        node_d.poll();

        while let Some(ev) = pp_ep.poll() {
            if let Incoming::Request(req) = ev
                && req.method() == DECODE_MEDIA.id()
            {
                let (dreq, resp) = req.take(&DECODE_MEDIA).expect("take DECODE_MEDIA");
                assert_eq!(dreq.req_id, ReqId(701));
                assert_eq!(dreq.blob_id, 909);
                saw_decode_media = true;
                resp.reply(Ok(DecodeMediaReply {
                    media_id,
                    width: 28,
                    height: 28,
                    grid_h: 2,
                    grid_w: 2,
                    rgb8: vec![7u8; 28 * 28 * 3],
                }))
                .expect("reply DECODE_MEDIA");
            }
        }

        while let Some(ev) = gw_ep.poll() {
            match ev {
                Incoming::Reply { call, result } if call == submit_call => {
                    let reply = result
                        .expect("SUBMIT_JOB reply")
                        .take(&SUBMIT_JOB)
                        .expect("decode SubmitJobReply");
                    assert!(reply.accepted, "job rejected: {:?}", reply.reject_error);
                    submit_acked = true;
                }
                Incoming::StreamOpen(mut rx) => {
                    head = Some(rx.take_head(&RESPONSE_STREAM).expect("take head"));
                    open_streams.insert(rx.id(), rx);
                }
                Incoming::StreamItem { item, .. } => {
                    chunks.push(item.take(&RESPONSE_STREAM).expect("take chunk"));
                }
                Incoming::StreamEnd { stream, result } => {
                    open_streams.remove(&stream);
                    assert!(result.is_ok(), "RESPONSE_STREAM error: {result:?}");
                    stream_ended = true;
                }
                Incoming::Message(env) if env.method() == JOB_FAILED.id() => {
                    let failed = env.take(&JOB_FAILED);
                    panic!(
                        "unexpected JOB_FAILED over TCP (saw_decode_media={saw_decode_media}, p_sess={}, d_sess={}): {failed:?}",
                        p_link.session(p_link.peer(gw_link.name())).is_some(),
                        d_link.session(d_link.peer(gw_link.name())).is_some(),
                    );
                }
                _ => {}
            }
        }

        assert!(
            Instant::now() < flow_deadline,
            "TCP auto-dial flow timed out (submit_acked={submit_acked}, saw_decode_media={saw_decode_media}, stream_ended={stream_ended}, active={})",
            router_svc.router().active_count()
        );
        thread::sleep(Duration::from_millis(2));
    }

    assert!(
        saw_decode_media,
        "Prefill should auto-dial worker_link_addr for DECODE_MEDIA"
    );
    let head = head.expect("received ResponseHead over auto-dialed TCP link");
    assert_eq!(head.req_id, ReqId(701));
    assert_eq!(head.status_code, 200);
    assert!(head.is_stream);
    assert!(!chunks.is_empty());
    assert!(chunks.last().unwrap().is_final);
    assert!(node_p.is_drained());
    assert!(node_d.is_drained());

    node_p.shutdown(false);
    node_d.shutdown(false);
}

#[test]
fn parallel_stream_init_and_fabric_kv_dma_overlaps_and_delivers_buffered_tokens() {
    let mock_cfg = MockConfig {
        model_id: "mock-parallel-dma-model".into(),
        page_tokens: 4,
        vocab_size: 64,
        max_seqs: 4,
        max_queue_depth: 2,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        ..MockConfig::default()
    };

    let link = Link::new(LinkConfig {
        name: "parallel-dma-cluster".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let mut router_svc = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );

    let mut gw_ep = link.endpoint("gw", EndpointOpts::default()).unwrap();
    let ingress = IngressReturn {
        proc_name: link.name().into(),
        ep_id: gw_ep.id().0,
        link_addr: None,
    };

    let mt_pool = make_mt_pool();
    let stream_lane = mt_pool.lane("stream").unwrap();
    let domain = Domain::of(&mock_cfg.capabilities());

    let p_fabric = Fabric::new(FabricConfig {
        name: "node-p-par-dma".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let p_layouts = Arc::new(Layouts::default());
    let p_cache = Arc::new(LocalCache::new(domain.clone()));
    let p_built = build_mock_replica(
        mock_cfg.clone(),
        &p_fabric,
        &p_layouts,
        &p_cache,
        16,
        4,
        ReplicaRole::Prefill,
        None,
        "p0",
    );
    let p_ep = link.endpoint("node-p", EndpointOpts::default()).unwrap();
    let mut node_p = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-p".into(),
            ..NodeMasterConfig::new(router_addr, "loopback:node-p-par-dma")
        },
        link.clone(),
        p_ep,
        p_fabric,
        p_layouts,
        &mt_pool,
        stream_lane.clone(),
        Arc::new(DummyOutputFactory::new(64)),
        Vec::new(),
        vec![p_built.spec],
    )
    .unwrap();

    let entered = Arc::new(AtomicBool::new(false));
    let release = Arc::new(AtomicBool::new(false));
    let blocking_factory: Arc<dyn StreamOutputFactory> = Arc::new(BlockingOutputFactory {
        detokenizer: synthetic_detokenizer(64),
        entered: entered.clone(),
        release: release.clone(),
    });

    let d_fabric = Fabric::new(FabricConfig {
        name: "node-d-par-dma".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let d_layouts = Arc::new(Layouts::default());
    let d_cache = Arc::new(LocalCache::new(domain.clone()));
    let d_built = build_mock_replica(
        mock_cfg,
        &d_fabric,
        &d_layouts,
        &d_cache,
        16,
        4,
        ReplicaRole::Decode,
        Some(TierId::new("fast")),
        "d0",
    );
    let d_ep = link.endpoint("node-d", EndpointOpts::default()).unwrap();
    let mut node_d = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-d".into(),
            ..NodeMasterConfig::new(router_addr, "loopback:node-d-par-dma")
        },
        link.clone(),
        d_ep,
        d_fabric,
        d_layouts,
        &mt_pool,
        stream_lane,
        blocking_factory,
        Vec::new(),
        vec![d_built.spec],
    )
    .unwrap();

    register_nodes(&link, &mut router_svc, &mut [&mut node_p, &mut node_d]);

    let job = make_job(
        801,
        "mock-parallel-dma-model",
        "fast",
        &domain,
        vec![1, 2, 3, 4, 5, 6],
        5,
        ingress,
    );
    submit_job_and_wait_reply(
        &link,
        &mut router_svc,
        &mut [&mut node_p, &mut node_d],
        &mut gw_ep,
        router_addr,
        job,
    );

    // Wait until build_stream is actively blocked on the worker thread.
    let deadline = Instant::now() + Duration::from_secs(5);
    while !entered.load(Ordering::Acquire) {
        link.poll();
        router_svc.poll();
        node_p.poll();
        node_d.poll();
        assert!(
            Instant::now() < deadline,
            "timed out waiting for build_stream"
        );
        thread::sleep(Duration::from_millis(2));
    }

    // While build_stream is STILL blocked, Fabric KV DMA + decode must already have made
    // progress (prefill lease released once KV_LOADED(handoff_pulled=true) reached Router!).
    let dma_deadline = Instant::now() + Duration::from_secs(5);
    while node_p.active_prefill_count() > 0 || !node_p.is_drained() {
        link.poll();
        router_svc.poll();
        node_p.poll();
        node_d.poll();
        assert!(
            Instant::now() < dma_deadline,
            "Fabric KV DMA did not run concurrently while StreamInit was blocked"
        );
        thread::sleep(Duration::from_millis(2));
    }
    assert!(
        !release.load(Ordering::Acquire),
        "KV DMA must complete BEFORE build_stream is released"
    );

    // Now unblock build_stream and confirm all buffered tokens flush cleanly to Gateway!
    release.store(true, Ordering::Release);
    let mut open_streams = HashMap::new();
    let mut head = None;
    let mut chunks = Vec::new();
    let mut ended = false;
    let stream_deadline = Instant::now() + Duration::from_secs(5);
    while !ended || router_svc.router().active_count() > 0 {
        link.poll();
        router_svc.poll();
        node_p.poll();
        node_d.poll();
        while let Some(ev) = gw_ep.poll() {
            match ev {
                Incoming::StreamOpen(mut rx) => {
                    head = Some(rx.take_head(&RESPONSE_STREAM).unwrap());
                    open_streams.insert(rx.id(), rx);
                }
                Incoming::StreamItem { item, .. } => {
                    chunks.push(item.take(&RESPONSE_STREAM).unwrap());
                }
                Incoming::StreamEnd { stream, result } => {
                    open_streams.remove(&stream);
                    assert!(result.is_ok(), "stream error: {result:?}");
                    ended = true;
                }
                _ => {}
            }
        }
        assert!(
            Instant::now() < stream_deadline,
            "timed out draining stream"
        );
        thread::sleep(Duration::from_millis(2));
    }

    let head = head.expect("received ResponseHead");
    assert_eq!(head.req_id, ReqId(801));
    assert_eq!(head.status_code, 200);
    assert!(!chunks.is_empty());
    assert!(chunks.last().unwrap().is_final);
    assert_eq!(node_d.active_decode_count(), 0);
    assert!(node_d.is_drained());

    node_p.shutdown(false);
    node_d.shutdown(false);
}

#[test]
fn l1_to_l2_to_l3_storage_tier_eviction_and_reload_round_trip() {
    let mock_cfg = MockConfig {
        model_id: "mock-l3-model".into(),
        page_tokens: 4,
        vocab_size: 64,
        max_seqs: 4,
        max_queue_depth: 2,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        ..MockConfig::default()
    };

    let link = Link::new(LinkConfig {
        name: "node-l3-test".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();

    let mut policy = default_policy();
    policy.prefill.extra_pages = 0;
    policy.cache.low_free_percent = 50;
    policy.cache.target_free_percent = 100;
    let mut router_svc = RouterEndpoint::new(
        Router::new(
            hold_decode(policy),
            RouterConfig {
                min_gather_tokens: 0,
                ..RouterConfig::default()
            },
        ),
        link.clone(),
        router_ep,
    );

    let mut gw_ep = link.endpoint("gw", EndpointOpts::default()).unwrap();
    let ingress = IngressReturn {
        proc_name: link.name().into(),
        ep_id: gw_ep.id().0,
        link_addr: None,
    };

    let mt_pool = make_mt_pool();
    let stream_lane = mt_pool.lane("stream").unwrap();
    let factory: Arc<dyn StreamOutputFactory> = Arc::new(DummyOutputFactory::new(64));

    let fabric = Fabric::new(FabricConfig {
        name: "node-l3-storage".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let layouts = Arc::new(Layouts::default());
    let caps = mock_cfg.capabilities();
    let domain = Domain::of(&caps);
    let cache_domain = CacheDomain::from_capabilities(&caps);
    let local_cache = Arc::new(LocalCache::new(domain.clone()));

    let storage_pool = HostPool::alloc_with_config(
        &fabric,
        local_cache.as_ref(),
        &layouts,
        &caps,
        &HostPoolConfig {
            slots: 12,
            handoff_staging_slots: 0,
            opts: HostOpts::default(),
            align: 64,
            next_pool: None,
        },
    )
    .expect("alloc L3 Storage(0) pool");
    let host_local_pool = HostPool::alloc_with_config(
        &fabric,
        local_cache.as_ref(),
        &layouts,
        &caps,
        &HostPoolConfig {
            slots: 4,
            handoff_staging_slots: 0,
            opts: HostOpts::default(),
            align: 64,
            next_pool: Some(storage_pool.pool()),
        },
    )
    .expect("alloc L2 HostLocal pool");

    let built = build_mock_replica(
        mock_cfg,
        &fabric,
        &layouts,
        &local_cache,
        4,
        2,
        ReplicaRole::Prefill,
        None,
        "p0",
    );

    let p_ep = link.endpoint("node-p-l3", EndpointOpts::default()).unwrap();
    let mut node_p = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-p-l3".into(),
            ..NodeMasterConfig::new(router_addr, "loopback:node-l3-storage")
        },
        link.clone(),
        p_ep,
        fabric,
        layouts,
        &mt_pool,
        stream_lane,
        factory,
        vec![
            HostPoolAttachment {
                pool: host_local_pool,
                tier: CacheTier::HostLocal,
                domain: cache_domain.clone(),
                slots_per_kind: vec![(KindId(0), 4)],
                handoff_staging_slots: 0,
                scope: keel_router::StorageScope::Local,
            },
            HostPoolAttachment {
                pool: storage_pool,
                tier: CacheTier::Storage { priority: 0 },
                domain: cache_domain.clone(),
                slots_per_kind: vec![(KindId(0), 12)],
                handoff_staging_slots: 0,
                scope: keel_router::StorageScope::Local,
            },
        ],
        vec![built.spec],
    )
    .unwrap();

    register_nodes(&link, &mut router_svc, &mut [&mut node_p]);
    available_decoder(&mut router_svc);

    let run_prefill_and_cancel = |req_id: u64,
                                  tokens: Vec<u32>,
                                  router_svc: &mut RouterEndpoint<_>,
                                  node_p: &mut NodeMaster,
                                  gw_ep: &mut Endpoint| {
        let job = make_job(
            req_id,
            "mock-l3-model",
            "fast",
            &domain,
            tokens,
            4,
            ingress.clone(),
        );
        let keys = job.page_keys.clone();
        submit_job_and_wait_reply(&link, router_svc, &mut [node_p], gw_ep, router_addr, job);
        let dl = Instant::now() + Duration::from_secs(5);
        while router_svc.router().decode_queue_len() == 0 {
            link.poll();
            router_svc.poll();
            node_p.poll();
            assert!(Instant::now() < dl, "prefill {req_id} did not finish");
            thread::sleep(Duration::from_millis(2));
        }
        gw_ep
            .send(
                router_addr,
                &CANCEL_JOB,
                CancelJobMsg {
                    req_id: ReqId(req_id),
                },
                SendOpts {
                    prio: Prio::Urgent,
                    flush: Flush::Now,
                },
            )
            .unwrap();
        let dl = Instant::now() + Duration::from_secs(5);
        while router_svc.router().decode_queue_len() > 0 {
            link.poll();
            router_svc.poll();
            node_p.poll();
            assert!(Instant::now() < dl, "cancel {req_id} did not drain");
            thread::sleep(Duration::from_millis(2));
        }
        keys
    };

    // Prompt A (3 pages) -> evict L1 GPU -> L2 HostLocal.
    let keys_a = run_prefill_and_cancel(
        1,
        vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        &mut router_svc,
        &mut node_p,
        &mut gw_ep,
    );
    router_svc.router_mut().drive_cache_maintenance();
    let dl = Instant::now() + Duration::from_secs(5);
    loop {
        link.poll();
        router_svc.poll();
        node_p.poll();
        let occ = router_svc.router().cache().pool_occupancies();
        let l2_used = occ
            .iter()
            .find(|p| p.kind == KindId(0) && p.quota == 4 && p.used == 3);
        let l1_empty = occ
            .iter()
            .any(|p| p.kind == KindId(0) && p.quota == 4 && p.used == 0);
        if l2_used.is_some() && l1_empty {
            break;
        }
        assert!(Instant::now() < dl, "L1->L2 reclaim timed out: {occ:?}");
        thread::sleep(Duration::from_millis(2));
    }

    // Prompt B (3 pages) -> evict L1 GPU -> cascades L2 HostLocal -> L3 Storage(0)!
    let keys_b = run_prefill_and_cancel(
        2,
        vec![21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32],
        &mut router_svc,
        &mut node_p,
        &mut gw_ep,
    );
    router_svc.router_mut().drive_cache_maintenance();
    let dl = Instant::now() + Duration::from_secs(5);
    loop {
        link.poll();
        router_svc.poll();
        node_p.poll();
        let occ = router_svc.router().cache().pool_occupancies();
        let l3_used = occ
            .iter()
            .find(|p| p.kind == KindId(0) && p.quota == 12)
            .map(|p| p.used)
            .unwrap_or(0);
        if l3_used == 3 {
            break;
        }
        assert!(
            Instant::now() < dl,
            "L2->L3 Storage(0) cascade timed out: {occ:?}"
        );
        thread::sleep(Duration::from_millis(2));
    }

    // Prompt A now lives in L3 Storage(0) and Prompt B remains cached!
    assert_eq!(
        router_svc
            .router()
            .cache()
            .query_prefix(&cache_domain, &keys_a, &[], None)
            .usable_pages,
        3
    );
    assert_eq!(
        router_svc
            .router()
            .cache()
            .query_prefix(&cache_domain, &keys_b, &[], None)
            .usable_pages,
        3
    );

    // Re-submit Prompt A -> NodeMaster loads all 3 pages back from L3 Storage(0) into L1 GPU!
    let _ = run_prefill_and_cancel(
        3,
        vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        &mut router_svc,
        &mut node_p,
        &mut gw_ep,
    );

    node_p.shutdown(false);
}

#[test]
fn update_replica_sched_params_and_run_prefill_directive_propagate_to_replica() {
    use keel_engine::{
        Advance, BatchPolicy, PrefillAssemblyConfig as EnginePrefillAssemblyConfig,
        PrefillRequestDirective as EnginePrefillRequestDirective, SchedView, StepPlan,
    };
    use keel_router::policy::defaults::{
        BaselinePrefillPolicy, LeastLoadedPreprocess, LocalityCachePolicy,
    };
    use keel_router::{
        CompositePolicy, PrefillAssemblyConfig as RouterPrefillAssemblyConfig, PrefillDispatch,
        PrefillPolicy, PrefillRequestDirective as RouterPrefillRequestDirective, PrefillSchedView,
    };
    use parking_lot::Mutex;

    struct RecordingBatchPolicy {
        inner: DefaultPolicy,
        seen_configs: Arc<Mutex<Vec<EnginePrefillAssemblyConfig>>>,
        seen_plans: Arc<Mutex<Vec<(u64, EnginePrefillRequestDirective, u32)>>>,
    }

    impl BatchPolicy for RecordingBatchPolicy {
        fn plan(&mut self, view: &SchedView<'_>) -> Option<StepPlan> {
            let plan = self.inner.plan(view)?;
            let mut plans = self.seen_plans.lock();
            for member in &plan.members {
                if let Advance::Prefill { rows, .. } = member.advance
                    && let Some(seq) = view.ready.iter().find(|s| s.slot == member.slot)
                {
                    plans.push((seq.id, seq.prefill_directive, rows));
                }
            }
            Some(plan)
        }

        fn set_prefill_assembly_config(&mut self, cfg: EnginePrefillAssemblyConfig) {
            self.seen_configs.lock().push(cfg);
            self.inner.set_prefill_assembly_config(cfg);
        }

        fn prefill_chunk_hint(&self) -> u32 {
            self.inner.prefill_chunk_hint()
        }
    }

    struct DirectivePrefillPolicy {
        inner: BaselinePrefillPolicy,
        directive: RouterPrefillRequestDirective,
    }

    impl PrefillPolicy for DirectivePrefillPolicy {
        fn schedule_prefill(&mut self, view: &PrefillSchedView<'_>) -> Vec<PrefillDispatch> {
            self.inner
                .schedule_prefill(view)
                .into_iter()
                .map(|mut d| {
                    d.directive = self.directive;
                    d
                })
                .collect()
        }
    }

    let expected_router_cfg = RouterPrefillAssemblyConfig {
        cost_exponent: 0.25,
        planning_horizon_steps: 6,
        min_chunk_tokens: 4,
        max_concurrent_prefills: 2,
    };
    let expected_engine_cfg: EnginePrefillAssemblyConfig = expected_router_cfg;
    let expected_router_dir = RouterPrefillRequestDirective {
        group: Some(keel_scheduling::GroupBudget { id: 1, share: 3 }),
        cost: keel_scheduling::PrefillCost {
            base_ns: 12000,
            context_ns_per_128k: 800,
        },
        prefill_setup_us: 22000,
        min_chunk_tokens: Some(4),
        max_chunk_tokens: Some(4),
        handoff_lead_steps: 2,
        ..Default::default()
    };
    let expected_engine_dir: EnginePrefillRequestDirective = expected_router_dir;

    let mock_cfg = MockConfig {
        model_id: "mock-sched-params".into(),
        page_tokens: 4,
        vocab_size: 64,
        max_seqs: 4,
        max_batch_tokens: 16,
        max_queue_depth: 1,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        ..MockConfig::default()
    };

    let link = Link::new(LinkConfig {
        name: "sched-params-cluster".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let policy = CompositePolicy {
        preprocess: LeastLoadedPreprocess::default(),
        prefill: DirectivePrefillPolicy {
            inner: BaselinePrefillPolicy::default(),
            directive: expected_router_dir,
        },
        decode: HoldDecode,
        cache: LocalityCachePolicy::default(),
        handoff_lead: keel_router::LeadStepHandoffPolicy::default(),
    };
    let mut router_svc = RouterEndpoint::new(
        Router::new(policy, RouterConfig::default())
            .with_prefill_assembly(Some(RouterPrefillAssemblyConfig::default())),
        link.clone(),
        router_ep,
    );

    let mut gw_ep = link.endpoint("gw", EndpointOpts::default()).unwrap();
    let ingress = IngressReturn {
        proc_name: link.name().into(),
        ep_id: gw_ep.id().0,
        link_addr: None,
    };

    let mt_pool = make_mt_pool();
    let stream_lane = mt_pool.lane("stream").unwrap();
    let factory: Arc<dyn StreamOutputFactory> = Arc::new(DummyOutputFactory::new(64));

    let fabric = Fabric::new(FabricConfig {
        name: "node-p-sched".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let layouts = Arc::new(Layouts::default());
    let mut client = spawn_mock_engine_client(mock_cfg);
    let caps = client.capabilities().clone();
    let domain = Domain::of(&caps);
    let local_cache = Arc::new(LocalCache::new(domain.clone()));
    let kv_pool = KvPool::alloc_and_attach(
        &fabric,
        local_cache.as_ref(),
        &layouts,
        &mut client,
        &KvPoolSpec {
            every_page_slots: 32,
            boundary_slots: 0,
            handoff_slots: 4,
            align: 64,
            next_pool: None,
            ..KvPoolSpec::default()
        },
    )
    .unwrap();
    let seen_configs = Arc::new(Mutex::new(Vec::new()));
    let seen_plans = Arc::new(Mutex::new(Vec::new()));
    let replica = Replica::open(
        client,
        kv_pool,
        local_cache,
        fabric.clone(),
        layouts.clone(),
        Box::new(RecordingBatchPolicy {
            inner: DefaultPolicy {
                lookahead: false,
                ..DefaultPolicy::default()
            },
            seen_configs: seen_configs.clone(),
            seen_plans: seen_plans.clone(),
        }),
        ReplicaConfig::default(),
    )
    .unwrap();

    let p_ep = link.endpoint("node-p", EndpointOpts::default()).unwrap();
    let mut node_p = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-p".into(),
            ..NodeMasterConfig::new(router_addr, "loopback:node-p-sched")
        },
        link.clone(),
        p_ep,
        fabric,
        layouts,
        &mt_pool,
        stream_lane,
        factory,
        Vec::new(),
        vec![ManagedReplicaSpec {
            replica,
            role: ReplicaRole::Prefill,
            tier: None,
            ep_name: "p0".into(),
            slots_per_kind: vec![32, 4],
            role_rebuilder: None,
            cold_rebuilder: None,
        }],
    )
    .unwrap();

    node_p.start_register().unwrap();
    let reg_deadline = Instant::now() + Duration::from_secs(5);
    while !node_p.is_registered() {
        link.poll();
        router_svc.poll();
        node_p.poll();
        assert!(
            Instant::now() < reg_deadline,
            "timed out registering node_p"
        );
        thread::sleep(Duration::from_millis(2));
    }

    assert_eq!(
        std::mem::take(&mut *seen_configs.lock()),
        vec![EnginePrefillAssemblyConfig::default()]
    );
    available_decoder(&mut router_svc);
    let p_rid = node_p.replica_ids()[0];
    assert!(
        router_svc
            .router_mut()
            .update_replica_prefill_assembly(p_rid, expected_router_cfg)
    );

    let cfg_deadline = Instant::now() + Duration::from_secs(5);
    while seen_configs.lock().is_empty() {
        link.poll();
        router_svc.poll();
        node_p.poll();
        assert!(
            Instant::now() < cfg_deadline,
            "timed out waiting for UPDATE_REPLICA_SCHED_PARAMS delivery"
        );
        thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(*seen_configs.lock(), vec![expected_engine_cfg]);

    // Submit a 16-token prompt; max_chunk_tokens=4 in the directive must chunk it into 4 steps.
    let job = make_job(
        701,
        "mock-sched-params",
        "fast",
        &domain,
        (1..=16).collect(),
        4,
        ingress,
    );
    let submit_call = gw_ep
        .call(
            router_addr,
            &SUBMIT_JOB,
            job,
            CallOpts {
                prio: Prio::Normal,
                flush: Flush::Now,
                deadline: Some(Instant::now() + Duration::from_secs(5)),
            },
        )
        .unwrap();
    let mut accepted = false;
    let flow_deadline = Instant::now() + Duration::from_secs(5);
    while !accepted || router_svc.router().decode_queue_len() == 0 {
        link.poll();
        router_svc.poll();
        node_p.poll();
        while let Some(ev) = gw_ep.poll() {
            if let Incoming::Reply { call, result } = ev {
                assert_eq!(call, submit_call);
                let reply = result.unwrap().take(&SUBMIT_JOB).unwrap();
                assert!(reply.accepted, "job rejected: {:?}", reply.reject_error);
                accepted = true;
            }
        }
        assert!(
            Instant::now() < flow_deadline,
            "timed out waiting for chunked prefill completion"
        );
        thread::sleep(Duration::from_millis(2));
    }

    let recorded = seen_plans.lock().clone();
    assert_eq!(
        recorded.len(),
        4,
        "expected 4 chunks of 4 tokens: {recorded:?}"
    );
    for &(req_id, dir, rows) in &recorded {
        assert_eq!(req_id, 701);
        assert_eq!(dir, expected_engine_dir);
        assert_eq!(rows, 4);
    }

    node_p.shutdown(false);
}

fn run_outbound_backpressure_case(
    tag: &str,
    max_outbound_pending_frames: usize,
    max_outbound_pending_bytes: usize,
) {
    let mock_cfg = MockConfig {
        model_id: format!("mock-bp-{tag}"),
        page_tokens: 4,
        vocab_size: 64,
        max_seqs: 4,
        max_queue_depth: 1,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        ..MockConfig::default()
    };

    let link = Link::new(LinkConfig {
        name: format!("bp-cluster-{tag}"),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let mut router_svc = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );

    let mut gw_ep = link.endpoint("gw", EndpointOpts::default()).unwrap();
    let ingress = IngressReturn {
        proc_name: link.name().into(),
        ep_id: gw_ep.id().0,
        link_addr: None,
    };

    let mt_pool = make_mt_pool();
    let stream_lane = mt_pool.lane("stream").unwrap();
    let factory: Arc<dyn StreamOutputFactory> = Arc::new(DummyOutputFactory::new(64));
    let domain = Domain::of(&mock_cfg.capabilities());

    let p_fabric = Fabric::new(FabricConfig {
        name: format!("bp-p-{tag}"),
        ..FabricConfig::default()
    })
    .unwrap();
    let p_layouts = Arc::new(Layouts::default());
    let p_cache = Arc::new(LocalCache::new(domain.clone()));
    let p_built = build_mock_replica(
        mock_cfg.clone(),
        &p_fabric,
        &p_layouts,
        &p_cache,
        64,
        8,
        ReplicaRole::Prefill,
        None,
        "p0",
    );
    let p_ep = link.endpoint("node-p", EndpointOpts::default()).unwrap();
    let mut node_p = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-p".into(),
            ..NodeMasterConfig::new(router_addr, format!("loopback:bp-p-{tag}"))
        },
        link.clone(),
        p_ep,
        p_fabric,
        p_layouts,
        &mt_pool,
        stream_lane.clone(),
        factory.clone(),
        Vec::new(),
        vec![p_built.spec],
    )
    .unwrap();

    let d_fabric = Fabric::new(FabricConfig {
        name: format!("bp-d-{tag}"),
        ..FabricConfig::default()
    })
    .unwrap();
    let d_layouts = Arc::new(Layouts::default());
    let d_cache = Arc::new(LocalCache::new(domain.clone()));
    let d_built = build_mock_replica(
        mock_cfg,
        &d_fabric,
        &d_layouts,
        &d_cache,
        160,
        8,
        ReplicaRole::Decode,
        Some(TierId::new("fast")),
        "d0",
    );
    let d_ep = link.endpoint("node-d", EndpointOpts::default()).unwrap();
    let mut node_d = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-d".into(),
            stream_config: StreamConfig {
                min_tokens: 1,
                flush: Duration::from_millis(1),
                first_token_immediate: true,
                max_retries: 0,
            },
            max_outbound_pending_frames,
            max_outbound_pending_bytes,
            ..NodeMasterConfig::new(router_addr, format!("loopback:bp-d-{tag}"))
        },
        link.clone(),
        d_ep,
        d_fabric,
        d_layouts,
        &mt_pool,
        stream_lane,
        factory,
        Vec::new(),
        vec![d_built.spec],
    )
    .unwrap();

    register_nodes(&link, &mut router_svc, &mut [&mut node_p, &mut node_d]);

    // Submit a long streaming decode job and stop polling `gw_ep` so stream credit (64) drains
    // to 0 and outbound frames accumulate on `node_d` until backpressure protection aborts it.
    let slow_job = make_job(
        801,
        &format!("mock-bp-{tag}"),
        "fast",
        &domain,
        vec![1, 2, 3, 4, 5, 6],
        512,
        ingress.clone(),
    );
    submit_job_and_wait_reply(
        &link,
        &mut router_svc,
        &mut [&mut node_p, &mut node_d],
        &mut gw_ep,
        router_addr,
        slow_job,
    );

    let abort_deadline = Instant::now() + Duration::from_secs(10);
    while !(router_svc.router().active_count() == 0
        && node_d.active_decode_count() == 0
        && node_d.is_drained())
    {
        link.poll();
        router_svc.poll();
        node_p.poll();
        node_d.poll();
        assert!(
            Instant::now() < abort_deadline,
            "backpressure case '{tag}' timed out (active={}, decode={}, drained={})",
            router_svc.router().active_count(),
            node_d.active_decode_count(),
            node_d.is_drained()
        );
        thread::sleep(Duration::from_millis(2));
    }

    // Drain `gw_ep` and verify the stream was opened, filled its credit window, and aborted.
    let mut open_streams: HashMap<keel_link::StreamId, StreamRx> = HashMap::new();
    let mut saw_open = false;
    let mut received_items = 0usize;
    let mut saw_final_chunk = false;
    let mut end_result: Option<Result<(), keel_link::Error>> = None;
    let drain_deadline = Instant::now() + Duration::from_secs(5);
    while end_result.is_none() {
        link.poll();
        while let Some(ev) = gw_ep.poll() {
            match ev {
                Incoming::StreamOpen(mut rx) => {
                    let head = rx.take_head(&RESPONSE_STREAM).unwrap();
                    assert_eq!(head.req_id, ReqId(801));
                    saw_open = true;
                    open_streams.insert(rx.id(), rx);
                }
                Incoming::StreamItem { item, .. } => {
                    let chunk = item.take(&RESPONSE_STREAM).unwrap();
                    received_items += 1;
                    if chunk.is_final {
                        saw_final_chunk = true;
                    }
                }
                Incoming::StreamEnd { stream, result } => {
                    open_streams.remove(&stream);
                    end_result = Some(result);
                }
                _ => {}
            }
        }
        assert!(
            Instant::now() < drain_deadline,
            "timed out draining aborted stream for '{tag}'"
        );
        thread::sleep(Duration::from_millis(2));
    }

    assert!(saw_open, "expected RESPONSE_STREAM open for '{tag}'");
    assert!(
        received_items >= 64,
        "expected credit window (64) to be saturated before abort for '{tag}', got {received_items}"
    );
    assert!(
        !saw_final_chunk,
        "backpressure-aborted stream must not emit a normal final chunk"
    );
    assert!(
        end_result.as_ref().is_some_and(|r| r.is_err()),
        "expected aborted StreamEnd error for '{tag}', got {end_result:?}"
    );

    // Follow-up request on the same replicas must succeed cleanly, proving no leaked slots/leases.
    let follow_up = make_job(
        802,
        &format!("mock-bp-{tag}"),
        "fast",
        &domain,
        vec![10, 11, 12, 13],
        4,
        ingress,
    );
    submit_job_and_wait_reply(
        &link,
        &mut router_svc,
        &mut [&mut node_p, &mut node_d],
        &mut gw_ep,
        router_addr,
        follow_up,
    );
    let mut ok_ended = false;
    let mut ok_final = false;
    let ok_deadline = Instant::now() + Duration::from_secs(10);
    while !(ok_ended && router_svc.router().active_count() == 0) {
        link.poll();
        router_svc.poll();
        node_p.poll();
        node_d.poll();
        while let Some(ev) = gw_ep.poll() {
            match ev {
                Incoming::StreamOpen(mut rx) => {
                    let head = rx.take_head(&RESPONSE_STREAM).unwrap();
                    assert_eq!(head.req_id, ReqId(802));
                    open_streams.insert(rx.id(), rx);
                }
                Incoming::StreamItem { item, .. } => {
                    let chunk = item.take(&RESPONSE_STREAM).unwrap();
                    if chunk.is_final {
                        ok_final = true;
                    }
                }
                Incoming::StreamEnd { stream, result } => {
                    open_streams.remove(&stream);
                    assert!(result.is_ok(), "follow-up stream failed: {result:?}");
                    ok_ended = true;
                }
                _ => {}
            }
        }
        assert!(Instant::now() < ok_deadline, "follow-up request timed out");
        thread::sleep(Duration::from_millis(2));
    }
    assert!(ok_final, "follow-up request should emit final chunk");
    assert_eq!(node_d.active_decode_count(), 0);
    node_p.shutdown(false);
    node_d.shutdown(false);
}

#[test]
fn outbound_stream_backpressure_aborts_slow_client_and_releases_decode_lease() {
    run_outbound_backpressure_case("frames", 4, 16 << 20);
    run_outbound_backpressure_case("bytes", 256, 128);
}

fn collect_sse_content_for_request(
    link: &Link,
    router: &mut RouterEndpoint<impl keel_router::RouterPolicy>,
    nodes: &mut [&mut NodeMaster],
    gw_ep: &mut Endpoint,
    expected_req_id: ReqId,
    expected_prompt_tokens: u64,
    expected_completion_tokens: u64,
) -> String {
    let mut open_streams: HashMap<keel_link::StreamId, StreamRx> = HashMap::new();
    let mut chunks: Vec<EncodedChunk> = Vec::new();
    let mut ended = false;
    let deadline = Instant::now() + Duration::from_secs(10);
    // The final stream chunk can precede the engine's slot release receipt.
    while !(ended && router.router().active_count() == 0 && nodes.iter().all(|n| n.is_drained())) {
        link.poll();
        router.poll();
        for n in nodes.iter_mut() {
            n.poll();
        }
        while let Some(ev) = gw_ep.poll() {
            match ev {
                Incoming::StreamOpen(mut rx) => {
                    assert!(open_streams.is_empty() && !ended, "duplicate response");
                    let h = rx.take_head(&RESPONSE_STREAM).expect("take head");
                    assert_eq!(h.status_code, 200);
                    assert_eq!(h.req_id, expected_req_id);
                    open_streams.insert(rx.id(), rx);
                }
                Incoming::StreamItem { item, .. } => {
                    chunks.push(item.take(&RESPONSE_STREAM).expect("take chunk"));
                }
                Incoming::StreamEnd { stream, result } => {
                    assert!(open_streams.remove(&stream).is_some());
                    assert!(result.is_ok(), "stream ended with error: {result:?}");
                    ended = true;
                }
                Incoming::Message(env) if env.method() == JOB_FAILED.id() => {
                    panic!("unexpected JOB_FAILED: {:?}", env.take(&JOB_FAILED));
                }
                _ => {}
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for SSE and node drain (req={expected_req_id:?}, ended={ended}, active={})",
            router.router().active_count()
        );
        thread::sleep(Duration::from_millis(2));
    }

    let sse = String::from_utf8(
        chunks
            .into_iter()
            .flat_map(|c| c.payload)
            .collect::<Vec<u8>>(),
    )
    .expect("utf-8 sse");
    let mut content = String::new();
    let mut saw_done = false;
    let mut saw_usage = false;
    for line in sse.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            assert!(!saw_done, "duplicate completion");
            saw_done = true;
            continue;
        }
        let val: Value = serde_json::from_str(data).expect("valid sse json");
        if let Some(txt) = val["choices"][0]["delta"]["content"].as_str() {
            content.push_str(txt);
        }
        if !val["usage"].is_null() {
            assert!(!saw_usage, "duplicate usage");
            saw_usage = true;
            assert_eq!(val["usage"]["prompt_tokens"], expected_prompt_tokens);
            assert_eq!(
                val["usage"]["completion_tokens"],
                expected_completion_tokens
            );
        }
    }
    assert!(saw_done, "missing [DONE] in SSE:\n{sse}");
    assert!(saw_usage, "missing usage in SSE:\n{sse}");
    content
}

#[test]
fn async_pd_lead_handoff_pre_transfers_kv_and_commits_directly() {
    // Configure P with max_batch_tokens = 8 and page_tokens = 4 so a 22-token prompt executes
    // across 3 prefill steps (8 + 8 + 6), firing PREFILL_LEAD_TRIGGER after step 2 with 4 ready
    // full pages for P-Push pre-transfer while step 3 computes the remaining page + tail + state.
    let p_mock_cfg = MockConfig {
        model_id: "mock-async-lead-model".into(),
        page_tokens: 4,
        vocab_size: 64,
        max_seqs: 8,
        max_batch_tokens: 8,
        max_queue_depth: 1,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        ..MockConfig::default()
    };
    let d_mock_cfg = MockConfig {
        max_batch_tokens: 64,
        ..p_mock_cfg.clone()
    };

    // Baseline post-prefill (0, 0) disaggregated P->D handoff using identical MockConfig and
    // sampling seeds to verify bit-exact KV + Handoff state continuity across async P-Push handoff.
    let run_post_prefill_pd_reference =
        |req_id: u64, prompt: &[u32], max_new_tokens: u32| -> String {
            let link = Link::new(LinkConfig {
                name: format!("ref-post-pd-{req_id}"),
                ..LinkConfig::default()
            })
            .unwrap();
            let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
            let router_addr = router_ep.addr();
            let mut policy = default_policy();
            policy.handoff_lead = keel_router::LeadStepHandoffPolicy::post_prefill();
            let mut router_svc = RouterEndpoint::new(
                Router::new(policy, RouterConfig::default()),
                link.clone(),
                router_ep,
            );
            let mut gw_ep = link.endpoint("gw", EndpointOpts::default()).unwrap();
            let ingress = IngressReturn {
                proc_name: link.name().into(),
                ep_id: gw_ep.id().0,
                link_addr: None,
            };
            let mt_pool = make_mt_pool();
            let stream_lane = mt_pool.lane("stream").unwrap();
            let factory: Arc<dyn StreamOutputFactory> = Arc::new(DummyOutputFactory::new(64));
            let domain = Domain::of(&p_mock_cfg.capabilities());

            let p_fab = Fabric::new(FabricConfig {
                name: format!("ref-post-p-{req_id}"),
                ..FabricConfig::default()
            })
            .unwrap();
            let p_layouts = Arc::new(Layouts::default());
            let p_cache = Arc::new(LocalCache::new(domain.clone()));
            let p_built = build_mock_replica(
                p_mock_cfg.clone(),
                &p_fab,
                &p_layouts,
                &p_cache,
                32,
                8,
                ReplicaRole::Prefill,
                None,
                "p0",
            );
            let p_ep = link.endpoint("node-p", EndpointOpts::default()).unwrap();
            let mut node_p = NodeMaster::new(
                NodeMasterConfig {
                    control_ep: "node-p".into(),
                    ..NodeMasterConfig::new(router_addr, format!("loopback:ref-post-p-{req_id}"))
                },
                link.clone(),
                p_ep,
                p_fab,
                p_layouts,
                &mt_pool,
                stream_lane.clone(),
                factory.clone(),
                Vec::new(),
                vec![p_built.spec],
            )
            .unwrap();

            let d_fab = Fabric::new(FabricConfig {
                name: format!("ref-post-d-{req_id}"),
                ..FabricConfig::default()
            })
            .unwrap();
            let d_layouts = Arc::new(Layouts::default());
            let d_cache = Arc::new(LocalCache::new(domain.clone()));
            let d_built = build_mock_replica(
                d_mock_cfg.clone(),
                &d_fab,
                &d_layouts,
                &d_cache,
                32,
                8,
                ReplicaRole::Decode,
                Some(TierId::new("fast")),
                "d0",
            );
            let d_ep = link.endpoint("node-d", EndpointOpts::default()).unwrap();
            let mut node_d = NodeMaster::new(
                NodeMasterConfig {
                    control_ep: "node-d".into(),
                    stream_config: StreamConfig {
                        min_tokens: 1,
                        flush: Duration::from_millis(5),
                        first_token_immediate: true,
                        max_retries: 0,
                    },
                    ..NodeMasterConfig::new(router_addr, format!("loopback:ref-post-d-{req_id}"))
                },
                link.clone(),
                d_ep,
                d_fab,
                d_layouts,
                &mt_pool,
                stream_lane,
                factory,
                Vec::new(),
                vec![d_built.spec],
            )
            .unwrap();

            register_nodes(&link, &mut router_svc, &mut [&mut node_p, &mut node_d]);
            let job = make_job(
                req_id,
                "mock-async-lead-model",
                "fast",
                &domain,
                prompt.to_vec(),
                max_new_tokens,
                ingress,
            );
            submit_job_and_wait_reply(
                &link,
                &mut router_svc,
                &mut [&mut node_p, &mut node_d],
                &mut gw_ep,
                router_addr,
                job,
            );
            let content = collect_sse_content_for_request(
                &link,
                &mut router_svc,
                &mut [&mut node_p, &mut node_d],
                &mut gw_ep,
                ReqId(req_id),
                prompt.len() as u64,
                u64::from(max_new_tokens),
            );
            assert_eq!(node_d.handoff_commit_received_count(), 0);
            content
        };

    let long_prompt: Vec<u32> = (1..=22).collect();
    let short_prompt: Vec<u32> = vec![3, 4, 5, 6, 7, 8];
    let expected_long = run_post_prefill_pd_reference(901, &long_prompt, 6);
    let expected_short = run_post_prefill_pd_reference(902, &short_prompt, 5);

    let link = Link::new(LinkConfig {
        name: "async-lead-cluster".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    // Use default (1, 1) LeadStepHandoffPolicy!
    let mut router_svc = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );
    let mut gw_ep = link.endpoint("gw", EndpointOpts::default()).unwrap();
    let ingress = IngressReturn {
        proc_name: link.name().into(),
        ep_id: gw_ep.id().0,
        link_addr: None,
    };

    let mt_pool = make_mt_pool();
    let stream_lane = mt_pool.lane("stream").unwrap();
    let factory: Arc<dyn StreamOutputFactory> = Arc::new(DummyOutputFactory::new(64));
    let domain = Domain::of(&p_mock_cfg.capabilities());

    let p_fabric = Fabric::new(FabricConfig {
        name: "async-lead-p".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let p_layouts = Arc::new(Layouts::default());
    let p_cache = Arc::new(LocalCache::new(domain.clone()));
    let p_built = build_mock_replica(
        p_mock_cfg,
        &p_fabric,
        &p_layouts,
        &p_cache,
        32,
        8,
        ReplicaRole::Prefill,
        None,
        "p0",
    );
    let p_ep = link.endpoint("node-p", EndpointOpts::default()).unwrap();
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
            ..NodeMasterConfig::new(router_addr, "loopback:async-lead-p")
        },
        link.clone(),
        p_ep,
        p_fabric,
        p_layouts,
        &mt_pool,
        stream_lane.clone(),
        factory.clone(),
        Vec::new(),
        vec![p_built.spec],
    )
    .unwrap();

    let d_fabric = Fabric::new(FabricConfig {
        name: "async-lead-d".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let d_layouts = Arc::new(Layouts::default());
    let d_cache = Arc::new(LocalCache::new(domain.clone()));
    let d_built = build_mock_replica(
        d_mock_cfg,
        &d_fabric,
        &d_layouts,
        &d_cache,
        32,
        8,
        ReplicaRole::Decode,
        Some(TierId::new("fast")),
        "d0",
    );
    let d_ep = link.endpoint("node-d", EndpointOpts::default()).unwrap();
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
            ..NodeMasterConfig::new(router_addr, "loopback:async-lead-d")
        },
        link.clone(),
        d_ep,
        d_fabric,
        d_layouts,
        &mt_pool,
        stream_lane,
        factory,
        Vec::new(),
        vec![d_built.spec],
    )
    .unwrap();

    register_nodes(&link, &mut router_svc, &mut [&mut node_p, &mut node_d]);

    // 1. Multi-step long prompt -> triggers PREFILL_LEAD_TRIGGER -> P-Push pre-transfer + final delta + direct HANDOFF_COMMIT.
    let long_job = make_job(
        901,
        "mock-async-lead-model",
        "fast",
        &domain,
        long_prompt,
        6,
        ingress.clone(),
    );
    submit_job_and_wait_reply(
        &link,
        &mut router_svc,
        &mut [&mut node_p, &mut node_d],
        &mut gw_ep,
        router_addr,
        long_job,
    );
    let got_long = collect_sse_content_for_request(
        &link,
        &mut router_svc,
        &mut [&mut node_p, &mut node_d],
        &mut gw_ep,
        ReqId(901),
        22,
        6,
    );
    assert_eq!(
        got_long, expected_long,
        "multi-step async P->D handoff token output must match single-replica reference exactly"
    );
    assert!(
        node_p.pre_transfer_push_count() >= 1,
        "expected P-Push pre-transfer on multi-step prompt, got {}",
        node_p.pre_transfer_push_count()
    );
    assert!(
        node_p.final_delta_push_count() >= 1,
        "expected P-Push final delta on multi-step prompt"
    );
    assert_eq!(node_d.handoff_commit_received_count(), 1);
    assert!(node_p.is_drained());
    assert!(node_d.is_drained());

    // 2. Short 1-step prompt -> fast-path binds D immediately on dispatch + direct HANDOFF_COMMIT.
    let short_job = make_job(
        902,
        "mock-async-lead-model",
        "fast",
        &domain,
        short_prompt,
        5,
        ingress,
    );
    submit_job_and_wait_reply(
        &link,
        &mut router_svc,
        &mut [&mut node_p, &mut node_d],
        &mut gw_ep,
        router_addr,
        short_job,
    );
    let got_short = collect_sse_content_for_request(
        &link,
        &mut router_svc,
        &mut [&mut node_p, &mut node_d],
        &mut gw_ep,
        ReqId(902),
        6,
        5,
    );
    assert_eq!(
        got_short, expected_short,
        "single-step fast-path async P->D handoff token output must match single-replica reference exactly"
    );
    assert_eq!(node_d.handoff_commit_received_count(), 2);
    assert!(node_p.is_drained());
    assert!(node_d.is_drained());
}

#[test]
fn handoff_commit_reordered_before_prepare_decode_still_succeeds() {
    use keel_router::wire::{HANDOFF_COMMIT, HandoffCommitMsg, PREPARE_DECODE, PrepareDecodeCmd};
    use keel_router::{LeaseId, NodeId, PromptUsage, SlotRef};

    let mock_cfg = MockConfig {
        model_id: "mock-reorder-model".into(),
        page_tokens: 4,
        vocab_size: 64,
        max_seqs: 4,
        max_batch_tokens: 64,
        max_queue_depth: 1,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        ..MockConfig::default()
    };

    let link = Link::new(LinkConfig {
        name: "reorder-cluster".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let mut router_svc = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );
    let mut gw_ep = link.endpoint("gw", EndpointOpts::default()).unwrap();
    let ingress = IngressReturn {
        proc_name: link.name().into(),
        ep_id: gw_ep.id().0,
        link_addr: None,
    };
    let fake_p_ep = link.endpoint("fake-p", EndpointOpts::default()).unwrap();

    let mt_pool = make_mt_pool();
    let stream_lane = mt_pool.lane("stream").unwrap();
    let factory: Arc<dyn StreamOutputFactory> = Arc::new(DummyOutputFactory::new(64));
    let domain = Domain::of(&mock_cfg.capabilities());

    let d_fabric = Fabric::new(FabricConfig {
        name: "reorder-d".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let d_layouts = Arc::new(Layouts::default());
    let d_cache = Arc::new(LocalCache::new(domain.clone()));
    let d_built = build_mock_replica(
        mock_cfg,
        &d_fabric,
        &d_layouts,
        &d_cache,
        16,
        4,
        ReplicaRole::Decode,
        Some(TierId::new("fast")),
        "d0",
    );
    let d_ep = link.endpoint("node-d", EndpointOpts::default()).unwrap();
    let d_addr = d_ep.addr();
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
            ..NodeMasterConfig::new(router_addr, "loopback:reorder-d")
        },
        link.clone(),
        d_ep,
        d_fabric,
        d_layouts,
        &mt_pool,
        stream_lane,
        factory,
        Vec::new(),
        vec![d_built.spec],
    )
    .unwrap();

    register_nodes(&link, &mut router_svc, &mut [&mut node_d]);

    let d_rep = node_d.replica_ids()[0];
    let d_global_kv = node_d
        .local_to_global_region(keel_engine::RegionId(0))
        .expect("d kv region");
    let d_global_state = node_d
        .local_to_global_region(keel_engine::RegionId(1))
        .expect("d state region");

    let req_id = ReqId(950);
    let prompt = vec![1, 2, 3, 4, 5, 6];
    let job = make_job(
        req_id.0,
        "mock-reorder-model",
        "fast",
        &domain,
        prompt,
        4,
        ingress,
    );

    let page_slots: Vec<SlotRef> = (0..6)
        .map(|index| SlotRef {
            span: None,
            region: d_global_kv,
            index,
        })
        .collect();
    let prepare = PrepareDecodeCmd {
        striped_kinds: Vec::new(),
        role_generation: 0,
        replica_id: d_rep,
        job,
        lease: LeaseId(950),
        prefill_node: NodeId(99),
        prefill_replica: keel_router::ReplicaId(99),
        prefill_lease: LeaseId(949),
        prompt_pages: 2,
        matched_pages: 0,
        prompt_usage: PromptUsage {
            prompt_tokens: 6,
            cached_tokens: 0,
            best_candidate_tokens: 0,
            physical_hit_pages: 0,
            history_tokens: None,
            continuation: None,
        },
        page_tables: vec![(KindId(0), page_slots)],
        boundary_slots: Vec::new(),
        private_slots: vec![(
            KindId(1),
            SlotRef {
                span: None,
                region: d_global_state,
                index: 0,
            },
        )],
        loads: Vec::new(),
        shared_tickets: Vec::new(),
        load_ticket: None,
        region_exports: Vec::new(),
        peer_addrs: Vec::new(),
        frontier_capture: false,
    };
    // Retiring an earlier D lease must not suppress a retry's early commit.
    let mut retired = prepare.clone();
    retired.lease = LeaseId(948);
    retired.prefill_lease = LeaseId(947);
    router_svc
        .endpoint()
        .send(d_addr, &PREPARE_DECODE, retired, SendOpts::default())
        .unwrap();
    router_svc
        .endpoint()
        .send(
            d_addr,
            &keel_router::wire::CANCEL_ON_NODE,
            keel_router::wire::CancelOnNodeMsg {
                req_id,
                replica_id: Some(d_rep),
            },
            SendOpts::default(),
        )
        .unwrap();
    link.poll();
    node_d.poll();
    assert_eq!(node_d.active_decode_count(), 0);

    // An older producer finishes after the live commit and before PrepareDecode.
    for decode_lease in [LeaseId(950), LeaseId(948)] {
        fake_p_ep
            .send(
                d_addr,
                &HANDOFF_COMMIT,
                HandoffCommitMsg {
                    span_lengths: Vec::new(),
                    decode_lease,
                    req_id,
                    replica_id: d_rep,
                    first_token: 17,
                    first_token_logprob: None,
                    sealed_pages: 1,
                    prompt_usage: PromptUsage {
                        prompt_tokens: 6,
                        cached_tokens: 0,
                        best_candidate_tokens: 0,
                        physical_hit_pages: 0,
                        history_tokens: None,
                        continuation: None,
                    },
                    ok: decode_lease == LeaseId(950),
                    error: None,
                },
                SendOpts {
                    prio: Prio::Urgent,
                    flush: Flush::Now,
                },
            )
            .expect("send early HANDOFF_COMMIT");
    }

    link.poll();
    node_d.poll();
    assert_eq!(node_d.handoff_commit_received_count(), 2);
    assert_eq!(node_d.active_decode_count(), 0);
    assert!(
        !node_d.is_drained(),
        "early commit must be stashed awaiting PREPARE_DECODE"
    );

    // Step 2: Now deliver Router->D PREPARE_DECODE after the commit has already been buffered.
    // Repeated preparation must preserve the commit and the active DMA gate.
    for cmd in [prepare.clone(), prepare] {
        router_svc
            .endpoint()
            .send(
                d_addr,
                &PREPARE_DECODE,
                cmd,
                SendOpts {
                    prio: Prio::Normal,
                    flush: Flush::Now,
                },
            )
            .expect("send late PREPARE_DECODE");
    }

    let mut open_streams: HashMap<keel_link::StreamId, StreamRx> = HashMap::new();
    let mut chunks: Vec<EncodedChunk> = Vec::new();
    let mut stream_ended = false;
    let deadline = Instant::now() + Duration::from_secs(10);
    while !(stream_ended && node_d.is_drained()) {
        link.poll();
        router_svc.poll();
        node_d.poll();
        while let Some(ev) = gw_ep.poll() {
            match ev {
                Incoming::StreamOpen(mut rx) => {
                    let h = rx.take_head(&RESPONSE_STREAM).expect("take head");
                    assert_eq!(h.req_id, req_id);
                    open_streams.insert(rx.id(), rx);
                }
                Incoming::StreamItem { item, .. } => {
                    chunks.push(item.take(&RESPONSE_STREAM).expect("take chunk"));
                }
                Incoming::StreamEnd { stream, result } => {
                    open_streams.remove(&stream);
                    assert!(result.is_ok(), "reordered decode stream failed: {result:?}");
                    stream_ended = true;
                }
                _ => {}
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for reordered HANDOFF_COMMIT + PREPARE_DECODE (ended={stream_ended}, drained={})",
            node_d.is_drained()
        );
        thread::sleep(Duration::from_millis(2));
    }

    let sse = String::from_utf8(
        chunks
            .into_iter()
            .flat_map(|c| c.payload)
            .collect::<Vec<u8>>(),
    )
    .expect("utf-8 sse");
    let mut combined = String::new();
    for line in sse.lines() {
        if let Some(data) = line.strip_prefix("data: ")
            && data != "[DONE]"
            && let Ok(val) = serde_json::from_str::<Value>(data)
            && let Some(txt) = val["choices"][0]["delta"]["content"].as_str()
        {
            combined.push_str(txt);
        }
    }
    assert!(
        combined.starts_with("t17 "),
        "reordered HANDOFF_COMMIT must emit first_token 17 first, got: {combined:?}"
    );
    let emitted_count = combined.split_whitespace().count();
    assert_eq!(
        emitted_count, 4,
        "expected 4 total tokens (first_token + 3 decoded), got: {combined:?}"
    );
    assert!(node_d.is_drained());
}

#[test]
fn early_shared_load_done_before_prepare_decode_activates_without_stall() {
    use keel_router::wire::{
        HANDOFF_COMMIT, HandoffCommitMsg, PREPARE_DECODE, PrepareDecodeCmd, SHARED_LOAD_DONE,
        SharedLoadDoneMsg,
    };
    use keel_router::{LeaseId, NodeId, PromptUsage, SlotRef, TicketId};

    let mock_cfg = MockConfig {
        model_id: "mock-early-shared-model".into(),
        page_tokens: 4,
        vocab_size: 64,
        max_seqs: 4,
        max_batch_tokens: 64,
        max_queue_depth: 1,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        ..MockConfig::default()
    };

    let link = Link::new(LinkConfig {
        name: "early-shared-cluster".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let mut router_svc = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );
    let mut gw_ep = link.endpoint("gw", EndpointOpts::default()).unwrap();
    let ingress = IngressReturn {
        proc_name: link.name().into(),
        ep_id: gw_ep.id().0,
        link_addr: None,
    };

    let mt_pool = make_mt_pool();
    let stream_lane = mt_pool.lane("stream").unwrap();
    let factory: Arc<dyn StreamOutputFactory> = Arc::new(DummyOutputFactory::new(64));
    let domain = Domain::of(&mock_cfg.capabilities());

    let d_fabric = Fabric::new(FabricConfig {
        name: "early-shared-d".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let d_layouts = Arc::new(Layouts::default());
    let d_cache = Arc::new(LocalCache::new(domain.clone()));
    let d_built = build_mock_replica(
        mock_cfg,
        &d_fabric,
        &d_layouts,
        &d_cache,
        16,
        4,
        ReplicaRole::Decode,
        Some(TierId::new("fast")),
        "d0",
    );
    let d_ep = link.endpoint("node-d", EndpointOpts::default()).unwrap();
    let d_addr = d_ep.addr();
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
            ..NodeMasterConfig::new(router_addr, "loopback:early-shared-d")
        },
        link.clone(),
        d_ep,
        d_fabric,
        d_layouts,
        &mt_pool,
        stream_lane,
        factory,
        Vec::new(),
        vec![d_built.spec],
    )
    .unwrap();

    register_nodes(&link, &mut router_svc, &mut [&mut node_d]);
    let d_rep = node_d.replica_ids()[0];
    let d_global_kv = node_d
        .local_to_global_region(keel_engine::RegionId(0))
        .expect("d kv region");
    let d_global_state = node_d
        .local_to_global_region(keel_engine::RegionId(1))
        .expect("d state region");

    // 1. SHARED_LOAD_DONE arrives BEFORE PREPARE_DECODE!
    let early_ticket = TicketId(777);
    router_svc
        .endpoint()
        .send(
            d_addr,
            &SHARED_LOAD_DONE,
            SharedLoadDoneMsg {
                replica_id: d_rep,
                ticket: early_ticket,
                ok: true,
            },
            SendOpts {
                prio: Prio::Normal,
                flush: Flush::Now,
            },
        )
        .expect("send early SHARED_LOAD_DONE");
    link.poll();
    node_d.poll();

    // 2. Deliver PREPARE_DECODE referencing `early_ticket` + HANDOFF_COMMIT.
    let req_id = ReqId(960);
    let job = make_job(
        req_id.0,
        "mock-early-shared-model",
        "fast",
        &domain,
        vec![1, 2, 3, 4, 5, 6],
        3,
        ingress,
    );
    let page_slots: Vec<SlotRef> = (0..6)
        .map(|index| SlotRef {
            span: None,
            region: d_global_kv,
            index,
        })
        .collect();
    let prepare = PrepareDecodeCmd {
        striped_kinds: Vec::new(),
        role_generation: 0,
        replica_id: d_rep,
        job,
        lease: LeaseId(960),
        prefill_node: NodeId(99),
        prefill_replica: keel_router::ReplicaId(99),
        prefill_lease: LeaseId(959),
        prompt_pages: 2,
        matched_pages: 0,
        prompt_usage: PromptUsage {
            prompt_tokens: 6,
            cached_tokens: 0,
            best_candidate_tokens: 0,
            physical_hit_pages: 0,
            history_tokens: None,
            continuation: None,
        },
        page_tables: vec![(KindId(0), page_slots)],
        boundary_slots: Vec::new(),
        private_slots: vec![(
            KindId(1),
            SlotRef {
                span: None,
                region: d_global_state,
                index: 0,
            },
        )],
        loads: Vec::new(),
        shared_tickets: vec![early_ticket],
        load_ticket: None,
        region_exports: Vec::new(),
        peer_addrs: Vec::new(),
        frontier_capture: false,
    };

    // A lost shared-load notification must not hold a prepared decode forever.
    let mut orphan = prepare.clone();
    orphan.job.req_id = ReqId(958);
    orphan.lease = LeaseId(958);
    orphan.shared_tickets = vec![TicketId(778)];
    node_d
        .replica_mut(d_rep)
        .unwrap()
        .set_load_timeout(Duration::from_millis(200));
    router_svc
        .endpoint()
        .send(
            d_addr,
            &PREPARE_DECODE,
            orphan,
            SendOpts {
                flush: Flush::Now,
                ..Default::default()
            },
        )
        .unwrap();
    let until = Instant::now() + Duration::from_secs(1);
    while node_d.active_decode_count() == 0 {
        link.poll();
        node_d.poll();
        assert!(Instant::now() < until, "orphaned decode was not admitted");
    }
    assert_eq!(node_d.active_decode_count(), 1);
    let until = Instant::now() + Duration::from_secs(1);
    while !node_d.is_drained() {
        node_d.poll();
        assert!(Instant::now() < until, "orphaned decode did not drain");
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(node_d.active_decode_count(), 0);
    assert!(
        router_svc.endpoint().pending() > 0,
        "missing completion report"
    );
    router_svc
        .endpoint()
        .send(d_addr, &PREPARE_DECODE, prepare, SendOpts::default())
        .unwrap();
    router_svc
        .endpoint()
        .send(
            d_addr,
            &HANDOFF_COMMIT,
            HandoffCommitMsg {
                span_lengths: Vec::new(),
                decode_lease: LeaseId(960),
                req_id,
                replica_id: d_rep,
                first_token: 21,
                first_token_logprob: None,
                sealed_pages: 1,
                prompt_usage: PromptUsage {
                    prompt_tokens: 6,
                    cached_tokens: 0,
                    best_candidate_tokens: 0,
                    physical_hit_pages: 0,
                    history_tokens: None,
                    continuation: None,
                },
                ok: true,
                error: None,
            },
            SendOpts {
                prio: Prio::Normal,
                flush: Flush::Now,
            },
        )
        .expect("send HANDOFF_COMMIT");

    let mut open_streams: HashMap<keel_link::StreamId, StreamRx> = HashMap::new();
    let mut stream_ended = false;
    let deadline = Instant::now() + Duration::from_secs(10);
    while !(stream_ended && node_d.is_drained()) {
        link.poll();
        router_svc.poll();
        node_d.poll();
        while let Some(ev) = gw_ep.poll() {
            match ev {
                Incoming::StreamOpen(mut rx) => {
                    let h = rx.take_head(&RESPONSE_STREAM).expect("take head");
                    assert_eq!(h.req_id, req_id);
                    open_streams.insert(rx.id(), rx);
                }
                Incoming::StreamItem { item, .. } => {
                    let _ = item.take(&RESPONSE_STREAM).expect("take chunk");
                }
                Incoming::StreamEnd { stream, result } => {
                    open_streams.remove(&stream);
                    assert!(
                        result.is_ok(),
                        "early-shared decode stream failed: {result:?}"
                    );
                    stream_ended = true;
                }
                _ => {}
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for early SHARED_LOAD_DONE + PREPARE_DECODE"
        );
        thread::sleep(Duration::from_millis(2));
    }
}

struct GatedSlaveControl {
    pause_after_steps: usize,
    paused: Arc<AtomicBool>,
    held_steps: Arc<std::sync::atomic::AtomicUsize>,
}

fn spawn_gated_engine_client(cfg: MockConfig, ctrl: GatedSlaveControl) -> EngineClient {
    let id = NEXT_UDS_ID.fetch_add(1, Ordering::Relaxed);
    let path = PathBuf::from(format!(
        "/tmp/keel-node-gated-{}-{id}.sock",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&path);
    let listener = SlaveListener::bind(&path).expect("bind gated UDS listener");
    let path_cleanup = path.clone();
    thread::spawn(move || {
        if let Ok(conn) = listener.accept() {
            let mut seen_steps = 0usize;
            let _ = keel_engine_mock::run_slave_with_step_hook(cfg, conn, || {
                seen_steps += 1;
                if seen_steps > ctrl.pause_after_steps && ctrl.paused.load(Ordering::Acquire) {
                    ctrl.held_steps.fetch_add(1, Ordering::Release);
                    let hold_dl = Instant::now() + Duration::from_secs(10);
                    while ctrl.paused.load(Ordering::Acquire) && Instant::now() < hold_dl {
                        thread::sleep(Duration::from_millis(2));
                    }
                }
            });
        }
        let _ = std::fs::remove_file(&path_cleanup);
    });
    EngineClient::connect(&path, ClientConfig::default()).expect("connect gated engine client")
}

#[allow(clippy::too_many_arguments)]
fn build_gated_replica(
    cfg: MockConfig,
    ctrl: GatedSlaveControl,
    fabric: &Arc<Fabric>,
    layouts: &Arc<Layouts>,
    local_cache: &Arc<LocalCache>,
    every_page_slots: u32,
    handoff_slots: u32,
    role: ReplicaRole,
    tier: Option<TierId>,
    ep_name: &str,
) -> BuiltReplica {
    let mut client = spawn_gated_engine_client(cfg, ctrl);
    let caps = client.capabilities().clone();
    let domain = Domain::of(&caps);
    let kv_pool = KvPool::alloc_and_attach(
        fabric,
        local_cache.as_ref(),
        layouts,
        &mut client,
        &KvPoolSpec {
            every_page_slots,
            boundary_slots: 0,
            handoff_slots,
            align: 64,
            next_pool: None,
            ..KvPoolSpec::default()
        },
    )
    .expect("alloc and attach gated KvPool");
    let slots_per_kind = caps
        .kv_kinds
        .iter()
        .map(|k| match k.coverage {
            keel_engine_protocol::Coverage::EveryPage => every_page_slots,
            keel_engine_protocol::Coverage::Boundary => 0,
            keel_engine_protocol::Coverage::Handoff => handoff_slots,
        })
        .collect();
    let replica = Replica::open(
        client,
        kv_pool,
        local_cache.clone(),
        fabric.clone(),
        layouts.clone(),
        Box::new(DefaultPolicy {
            lookahead: false,
            ..DefaultPolicy::default()
        }),
        ReplicaConfig {
            decode_pages: 2,
            grant_pages: 2,
            grow_watermark: 1,
            next_pool: None,
        },
    )
    .expect("open gated Replica");
    BuiltReplica {
        spec: ManagedReplicaSpec {
            replica,
            role,
            tier,
            ep_name: ep_name.into(),
            slots_per_kind,
            role_rebuilder: None,
            cold_rebuilder: None,
        },
        domain,
    }
}

#[test]
fn bound_prefill_cancel_and_backpressure_abort_wait_for_replica_exit_fence() {
    use std::sync::atomic::AtomicUsize;

    // --- Part A: Bound Prefill cancel holds PREFILL_HANDOFF_SENT until P Replica exits GPU ---
    let mock_cfg = MockConfig {
        model_id: "mock-fence-model".into(),
        page_tokens: 4,
        vocab_size: 64,
        max_seqs: 4,
        max_queue_depth: 1,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        ..MockConfig::default()
    };
    let domain = Domain::of(&mock_cfg.capabilities());

    let link = Link::new(LinkConfig {
        name: "fence-cluster-a".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let mut router_svc = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );
    let mut gw_ep = link.endpoint("gw", EndpointOpts::default()).unwrap();
    let ingress = IngressReturn {
        proc_name: link.name().into(),
        ep_id: gw_ep.id().0,
        link_addr: None,
    };

    let mt_pool = make_mt_pool();
    let stream_lane = mt_pool.lane("stream").unwrap();
    let factory: Arc<dyn StreamOutputFactory> = Arc::new(DummyOutputFactory::new(64));

    let p_paused = Arc::new(AtomicBool::new(true));
    let p_held = Arc::new(AtomicUsize::new(0));
    let p_fabric = Fabric::new(FabricConfig {
        name: "fence-p".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let p_layouts = Arc::new(Layouts::default());
    let p_cache = Arc::new(LocalCache::new(domain.clone()));
    let p_built = build_gated_replica(
        mock_cfg.clone(),
        GatedSlaveControl {
            pause_after_steps: 0,
            paused: p_paused.clone(),
            held_steps: p_held.clone(),
        },
        &p_fabric,
        &p_layouts,
        &p_cache,
        16,
        4,
        ReplicaRole::Prefill,
        None,
        "p0",
    );
    let p_ep = link.endpoint("node-p", EndpointOpts::default()).unwrap();
    let mut node_p = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-p".into(),
            ..NodeMasterConfig::new(router_addr, "loopback:fence-p")
        },
        link.clone(),
        p_ep,
        p_fabric,
        p_layouts,
        &mt_pool,
        stream_lane.clone(),
        factory.clone(),
        Vec::new(),
        vec![p_built.spec],
    )
    .unwrap();

    let d_fabric = Fabric::new(FabricConfig {
        name: "fence-d".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let d_layouts = Arc::new(Layouts::default());
    let d_cache = Arc::new(LocalCache::new(domain.clone()));
    let d_built = build_mock_replica(
        mock_cfg.clone(),
        &d_fabric,
        &d_layouts,
        &d_cache,
        16,
        4,
        ReplicaRole::Decode,
        Some(TierId::new("fast")),
        "d0",
    );
    let d_ep = link.endpoint("node-d", EndpointOpts::default()).unwrap();
    let mut node_d = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-d".into(),
            ..NodeMasterConfig::new(router_addr, "loopback:fence-d")
        },
        link.clone(),
        d_ep,
        d_fabric,
        d_layouts,
        &mt_pool,
        stream_lane.clone(),
        factory.clone(),
        Vec::new(),
        vec![d_built.spec],
    )
    .unwrap();

    register_nodes(&link, &mut router_svc, &mut [&mut node_p, &mut node_d]);

    let job = make_job(
        901,
        "mock-fence-model",
        "fast",
        &domain,
        vec![1, 2, 3, 4, 5, 6],
        8,
        ingress.clone(),
    );
    submit_job_and_wait_reply(
        &link,
        &mut router_svc,
        &mut [&mut node_p, &mut node_d],
        &mut gw_ep,
        router_addr,
        job,
    );

    // Wait until P's GPU step is actively held in-flight on the gated slave.
    let hold_dl = Instant::now() + Duration::from_secs(5);
    while p_held.load(Ordering::Acquire) == 0 {
        link.poll();
        router_svc.poll();
        node_p.poll();
        node_d.poll();
        assert!(
            Instant::now() < hold_dl,
            "P slave did not enter gated GPU step"
        );
        thread::sleep(Duration::from_millis(2));
    }

    // Cancel the bound request while P's GPU step is still in flight.
    gw_ep
        .send(
            router_addr,
            &CANCEL_JOB,
            CancelJobMsg { req_id: ReqId(901) },
            SendOpts {
                prio: Prio::Urgent,
                flush: Flush::Now,
            },
        )
        .unwrap();
    for _ in 0..25 {
        link.poll();
        router_svc.poll();
        node_p.poll();
        node_d.poll();
        thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(
        node_p.active_prefill_count(),
        1,
        "bound prefill must remain active until P Replica exits GPU step"
    );
    assert_eq!(
        router_svc.router().active_count(),
        1,
        "Router must keep Cancelling active until P confirms GPU exit fence"
    );

    // Release the GPU gate: P Replica finishes -> NodeMaster emits PREFILL_HANDOFF_SENT -> clean drain!
    p_paused.store(false, Ordering::Release);
    let done_dl = Instant::now() + Duration::from_secs(5);
    while !(node_p.active_prefill_count() == 0
        && node_p.is_drained()
        && node_d.is_drained()
        && router_svc.router().active_count() == 0)
    {
        link.poll();
        router_svc.poll();
        node_p.poll();
        node_d.poll();
        assert!(
            Instant::now() < done_dl,
            "timed out draining cancelled bound prefill"
        );
        thread::sleep(Duration::from_millis(2));
    }
    node_p.shutdown(false);
    node_d.shutdown(false);

    // --- Part B: Streaming backpressure abort holds FINISH_LEASE until D Replica exits GPU ---
    let link_b = Link::new(LinkConfig {
        name: "fence-cluster-b".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep_b = link_b.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr_b = router_ep_b.addr();
    let mut router_svc_b = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        link_b.clone(),
        router_ep_b,
    );
    let mut gw_ep_b = link_b.endpoint("gw", EndpointOpts::default()).unwrap();
    let ingress_b = IngressReturn {
        proc_name: link_b.name().into(),
        ep_id: gw_ep_b.id().0,
        link_addr: None,
    };

    let p_fabric_b = Fabric::new(FabricConfig {
        name: "fence-bp-p".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let p_layouts_b = Arc::new(Layouts::default());
    let p_cache_b = Arc::new(LocalCache::new(domain.clone()));
    let p_built_b = build_mock_replica(
        mock_cfg.clone(),
        &p_fabric_b,
        &p_layouts_b,
        &p_cache_b,
        16,
        4,
        ReplicaRole::Prefill,
        None,
        "p0",
    );
    let p_ep_b = link_b.endpoint("node-p", EndpointOpts::default()).unwrap();
    let mut node_p_b = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-p".into(),
            ..NodeMasterConfig::new(router_addr_b, "loopback:fence-bp-p")
        },
        link_b.clone(),
        p_ep_b,
        p_fabric_b,
        p_layouts_b,
        &mt_pool,
        stream_lane.clone(),
        factory.clone(),
        Vec::new(),
        vec![p_built_b.spec],
    )
    .unwrap();

    // Pause Decode on step 68: first_token emits 2 frames (role + content), steps 1..=62 fill
    // the 64-frame stream credit window, and steps 63..=67 queue 5 pending frames (> 4),
    // triggering backpressure abort right after Replica dispatches step 68 into the slave.
    let d_paused = Arc::new(AtomicBool::new(true));
    let d_held = Arc::new(AtomicUsize::new(0));
    let d_fabric_b = Fabric::new(FabricConfig {
        name: "fence-bp-d".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let d_layouts_b = Arc::new(Layouts::default());
    let d_cache_b = Arc::new(LocalCache::new(domain.clone()));
    let d_built_b = build_gated_replica(
        mock_cfg,
        GatedSlaveControl {
            pause_after_steps: 67,
            paused: d_paused.clone(),
            held_steps: d_held.clone(),
        },
        &d_fabric_b,
        &d_layouts_b,
        &d_cache_b,
        64,
        4,
        ReplicaRole::Decode,
        Some(TierId::new("fast")),
        "d0",
    );
    let d_ep_b = link_b.endpoint("node-d", EndpointOpts::default()).unwrap();
    let mut node_d_b = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-d".into(),
            stream_config: StreamConfig {
                min_tokens: 1,
                flush: Duration::from_millis(1),
                first_token_immediate: true,
                max_retries: 0,
            },
            max_outbound_pending_frames: 4,
            max_outbound_pending_bytes: 16 << 20,
            ..NodeMasterConfig::new(router_addr_b, "loopback:fence-bp-d")
        },
        link_b.clone(),
        d_ep_b,
        d_fabric_b,
        d_layouts_b,
        &mt_pool,
        stream_lane,
        factory,
        Vec::new(),
        vec![d_built_b.spec],
    )
    .unwrap();

    register_nodes(
        &link_b,
        &mut router_svc_b,
        &mut [&mut node_p_b, &mut node_d_b],
    );

    let bp_job = make_job(
        902,
        "mock-fence-model",
        "fast",
        &domain,
        vec![1, 2, 3, 4, 5, 6],
        256,
        ingress_b,
    );
    submit_job_and_wait_reply(
        &link_b,
        &mut router_svc_b,
        &mut [&mut node_p_b, &mut node_d_b],
        &mut gw_ep_b,
        router_addr_b,
        bp_job,
    );

    // Do NOT poll gw_ep_b so credit drains and backpressure aborts while D step 70 is held in GPU.
    let bp_hold_dl = Instant::now() + Duration::from_secs(10);
    while d_held.load(Ordering::Acquire) == 0 {
        link_b.poll();
        router_svc_b.poll();
        node_p_b.poll();
        node_d_b.poll();
        assert!(
            Instant::now() < bp_hold_dl,
            "D slave did not hit gated backpressure step"
        );
        thread::sleep(Duration::from_millis(2));
    }
    for _ in 0..25 {
        link_b.poll();
        router_svc_b.poll();
        node_p_b.poll();
        node_d_b.poll();
        thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(
        node_d_b.active_decode_count(),
        1,
        "backpressure-aborted decode must stay active until D Replica exits GPU step"
    );
    assert_eq!(
        router_svc_b.router().active_count(),
        1,
        "FINISH_LEASE must not be sent while D Replica GPU step is still in flight"
    );

    // Release D GPU gate -> Replica emits Finished -> NodeMaster sends FINISH_LEASE with backpressure error!
    d_paused.store(false, Ordering::Release);
    let bp_done_dl = Instant::now() + Duration::from_secs(10);
    while !(node_d_b.active_decode_count() == 0
        && node_d_b.is_drained()
        && router_svc_b.router().active_count() == 0)
    {
        link_b.poll();
        router_svc_b.poll();
        node_p_b.poll();
        node_d_b.poll();
        assert!(
            Instant::now() < bp_done_dl,
            "timed out draining backpressure-aborted decode"
        );
        thread::sleep(Duration::from_millis(2));
    }
    node_p_b.shutdown(false);
    node_d_b.shutdown(false);
}

#[test]
fn colocated_pd_cancel_by_replica_id_does_not_affect_other_side() {
    use keel_router::wire::{
        CANCEL_ON_NODE, CancelOnNodeMsg, HANDOFF_COMMIT, HandoffCommitMsg, PREPARE_DECODE,
        PrepareDecodeCmd, RUN_PREFILL, RunPrefillCmd,
    };
    use keel_router::{LeaseId, PrefillRequestDirective, PromptUsage, SlotRef};
    use std::sync::atomic::AtomicUsize;

    let mock_cfg = MockConfig {
        model_id: "mock-coloc-model".into(),
        page_tokens: 4,
        vocab_size: 64,
        max_seqs: 4,
        max_queue_depth: 1,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        ..MockConfig::default()
    };
    let domain = Domain::of(&mock_cfg.capabilities());

    let link = Link::new(LinkConfig {
        name: "coloc-cluster".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let mut router_svc = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );
    let mut gw_ep = link.endpoint("gw", EndpointOpts::default()).unwrap();
    let ingress = IngressReturn {
        proc_name: link.name().into(),
        ep_id: gw_ep.id().0,
        link_addr: None,
    };

    let mt_pool = make_mt_pool();
    let stream_lane = mt_pool.lane("stream").unwrap();
    let factory: Arc<dyn StreamOutputFactory> = Arc::new(DummyOutputFactory::new(64));

    let fabric = Fabric::new(FabricConfig {
        name: "coloc-pd".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let layouts = Arc::new(Layouts::default());
    let local_cache = Arc::new(LocalCache::new(domain.clone()));

    let p_paused = Arc::new(AtomicBool::new(true));
    let p_held = Arc::new(AtomicUsize::new(0));
    let p_built = build_gated_replica(
        mock_cfg.clone(),
        GatedSlaveControl {
            pause_after_steps: 0,
            paused: p_paused.clone(),
            held_steps: p_held.clone(),
        },
        &fabric,
        &layouts,
        &local_cache,
        16,
        4,
        ReplicaRole::Prefill,
        None,
        "p0",
    );
    let d_built = build_mock_replica(
        mock_cfg,
        &fabric,
        &layouts,
        &local_cache,
        16,
        4,
        ReplicaRole::Decode,
        Some(TierId::new("fast")),
        "d0",
    );

    let node_ep = link.endpoint("node-pd", EndpointOpts::default()).unwrap();
    let node_addr = node_ep.addr();
    let mut node = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-pd".into(),
            stream_config: StreamConfig {
                min_tokens: 1,
                flush: Duration::from_millis(5),
                first_token_immediate: true,
                max_retries: 0,
            },
            ..NodeMasterConfig::new(router_addr, "loopback:coloc-pd")
        },
        link.clone(),
        node_ep,
        fabric,
        layouts,
        &mt_pool,
        stream_lane,
        factory,
        Vec::new(),
        vec![p_built.spec, d_built.spec],
    )
    .unwrap();

    register_nodes(&link, &mut router_svc, &mut [&mut node]);
    let mut rids = node.replica_ids();
    rids.sort_by_key(|r| r.0);
    let p_rid = rids[0];
    let d_rid = rids[1];
    let p_kv_reg = node
        .local_to_global_region(keel_engine::RegionId(0))
        .unwrap();
    let p_ho_reg = node
        .local_to_global_region(keel_engine::RegionId(1))
        .unwrap();
    let d_kv_reg = node
        .local_to_global_region(keel_engine::RegionId(2))
        .unwrap();
    let d_ho_reg = node
        .local_to_global_region(keel_engine::RegionId(3))
        .unwrap();

    // Start BOTH Prefill (on p_rid, gated) and Prepared Decode (on d_rid) for the SAME req_id!
    let req_id = ReqId(777);
    let job = make_job(
        req_id.0,
        "mock-coloc-model",
        "fast",
        &domain,
        vec![1, 2, 3, 4, 5, 6],
        4,
        ingress,
    );
    router_svc
        .endpoint()
        .send(
            node_addr,
            &RUN_PREFILL,
            RunPrefillCmd {
                snapshots: None,
                restore_pos: None,
                restore_plan: None,
                optional_frontier_loads: Vec::new(),
                optional_frontier_tier: None,
                frontier_capture: false,
                role_generation: 0,
                local: None,
                replica_id: p_rid,
                job: job.clone(),
                lease: LeaseId(7001),
                matched_pages: 0,
                page_tables: vec![(
                    KindId(0),
                    (0..3)
                        .map(|index| SlotRef {
                            span: None,
                            region: p_kv_reg,
                            index,
                        })
                        .collect(),
                )],
                boundary_slots: Vec::new(),
                private_slots: vec![(
                    KindId(1),
                    SlotRef {
                        span: None,
                        region: p_ho_reg,
                        index: 0,
                    },
                )],
                loads: Vec::new(),
                shared_tickets: Vec::new(),
                load_ticket: None,
                region_exports: Vec::new(),
                peer_addrs: Vec::new(),
                directive: PrefillRequestDirective::default(),
            },
            SendOpts::default(),
        )
        .unwrap();
    router_svc
        .endpoint()
        .send(
            node_addr,
            &PREPARE_DECODE,
            PrepareDecodeCmd {
                striped_kinds: Vec::new(),
                role_generation: 0,
                replica_id: d_rid,
                job,
                lease: LeaseId(7002),
                prefill_node: node.node_id().unwrap(),
                prefill_replica: p_rid,
                prefill_lease: LeaseId(7001),
                prompt_pages: 2,
                matched_pages: 0,
                prompt_usage: PromptUsage {
                    prompt_tokens: 6,
                    cached_tokens: 0,
                    best_candidate_tokens: 0,
                    physical_hit_pages: 0,
                    history_tokens: None,
                    continuation: None,
                },
                page_tables: vec![(
                    KindId(0),
                    (0..6)
                        .map(|index| SlotRef {
                            span: None,
                            region: d_kv_reg,
                            index,
                        })
                        .collect(),
                )],
                boundary_slots: Vec::new(),
                private_slots: vec![(
                    KindId(1),
                    SlotRef {
                        span: None,
                        region: d_ho_reg,
                        index: 0,
                    },
                )],
                loads: Vec::new(),
                shared_tickets: Vec::new(),
                load_ticket: None,
                region_exports: Vec::new(),
                peer_addrs: Vec::new(),
                frontier_capture: false,
            },
            SendOpts::default(),
        )
        .unwrap();

    let start_dl = Instant::now() + Duration::from_secs(5);
    while p_held.load(Ordering::Acquire) == 0 || node.active_decode_count() != 1 {
        link.poll();
        node.poll();
        assert!(
            Instant::now() < start_dl,
            "timed out starting colocated P and D"
        );
        thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(node.active_prefill_count(), 1);
    assert_eq!(node.active_decode_count(), 1);

    // Cancel ONLY the Prefill replica by replica_id: Decode prepared state & outbound_stream
    // MUST remain completely intact!
    router_svc
        .endpoint()
        .send(
            node_addr,
            &CANCEL_ON_NODE,
            CancelOnNodeMsg {
                req_id,
                replica_id: Some(p_rid),
            },
            SendOpts::default(),
        )
        .unwrap();
    p_paused.store(false, Ordering::Release);

    let p_done_dl = Instant::now() + Duration::from_secs(5);
    while node.active_prefill_count() != 0 {
        link.poll();
        node.poll();
        assert!(Instant::now() < p_done_dl, "timed out cancelling P replica");
        thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(
        node.active_decode_count(),
        1,
        "cancelling P replica_id must not tear down colocated D prepared_decode"
    );

    // Now commit D with HANDOFF_COMMIT and verify D still streams the complete response to gw_ep!
    router_svc
        .endpoint()
        .send(
            node_addr,
            &HANDOFF_COMMIT,
            HandoffCommitMsg {
                span_lengths: Vec::new(),
                req_id,
                decode_lease: LeaseId(7002),
                replica_id: d_rid,
                first_token: 12,
                first_token_logprob: None,
                sealed_pages: 1,
                prompt_usage: PromptUsage {
                    prompt_tokens: 6,
                    cached_tokens: 0,
                    best_candidate_tokens: 0,
                    physical_hit_pages: 0,
                    history_tokens: None,
                    continuation: None,
                },
                ok: true,
                error: None,
            },
            SendOpts::default(),
        )
        .unwrap();

    let mut open_streams: HashMap<keel_link::StreamId, StreamRx> = HashMap::new();
    let mut ended = false;
    let mut chunks = Vec::new();
    let d_done_dl = Instant::now() + Duration::from_secs(5);
    while !(ended && node.active_decode_count() == 0) {
        link.poll();
        node.poll();
        while let Some(ev) = gw_ep.poll() {
            match ev {
                Incoming::StreamOpen(mut rx) => {
                    let h = rx.take_head(&RESPONSE_STREAM).unwrap();
                    assert_eq!(h.req_id, req_id);
                    open_streams.insert(rx.id(), rx);
                }
                Incoming::StreamItem { item, .. } => {
                    chunks.push(item.take(&RESPONSE_STREAM).unwrap());
                }
                Incoming::StreamEnd { stream, result } => {
                    open_streams.remove(&stream);
                    assert!(
                        result.is_ok(),
                        "colocated D stream should succeed: {result:?}"
                    );
                    ended = true;
                }
                _ => {}
            }
        }
        assert!(
            Instant::now() < d_done_dl,
            "timed out finishing colocated D stream"
        );
        thread::sleep(Duration::from_millis(2));
    }
    assert!(
        !chunks.is_empty(),
        "colocated D must deliver response chunks after P-only cancel"
    );
    node.shutdown(false);
}

#[test]
fn pending_bind_targets_merges_incremental_bind_without_losing_slot_tables() {
    use keel_router::wire::{
        BIND_DECODE_TARGET, BindDecodeTargetCmd, PREPARE_DECODE, PrepareDecodeCmd, RUN_PREFILL,
        RunPrefillCmd,
    };
    use keel_router::{LeaseId, PrefillRequestDirective, PromptUsage, SlotRef};

    let mock_cfg = MockConfig {
        model_id: "mock-merge-bind".into(),
        page_tokens: 4,
        vocab_size: 64,
        max_seqs: 4,
        max_queue_depth: 1,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        ..MockConfig::default()
    };
    let domain = Domain::of(&mock_cfg.capabilities());

    let link = Link::new(LinkConfig {
        name: "merge-bind-cluster".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let mut router_svc = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );
    let mut gw_ep = link.endpoint("gw", EndpointOpts::default()).unwrap();
    let ingress = IngressReturn {
        proc_name: link.name().into(),
        ep_id: gw_ep.id().0,
        link_addr: None,
    };
    let mut media_ep = link.endpoint("pp-media", EndpointOpts::default()).unwrap();

    let mt_pool = make_mt_pool();
    let stream_lane = mt_pool.lane("stream").unwrap();
    let factory: Arc<dyn StreamOutputFactory> = Arc::new(DummyOutputFactory::new(64));

    let p_fabric = Fabric::new(FabricConfig {
        name: "merge-p".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let p_layouts = Arc::new(Layouts::default());
    let p_cache = Arc::new(LocalCache::new(domain.clone()));
    let p_built = build_mock_replica(
        mock_cfg.clone(),
        &p_fabric,
        &p_layouts,
        &p_cache,
        16,
        4,
        ReplicaRole::Prefill,
        None,
        "p0",
    );
    let p_ep = link.endpoint("node-p", EndpointOpts::default()).unwrap();
    let p_addr = p_ep.addr();
    let mut node_p = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-p".into(),
            ..NodeMasterConfig::new(router_addr, "loopback:merge-p")
        },
        link.clone(),
        p_ep,
        p_fabric,
        p_layouts,
        &mt_pool,
        stream_lane.clone(),
        factory.clone(),
        Vec::new(),
        vec![p_built.spec],
    )
    .unwrap();

    let d_fabric = Fabric::new(FabricConfig {
        name: "merge-d".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let d_layouts = Arc::new(Layouts::default());
    let d_cache = Arc::new(LocalCache::new(domain.clone()));
    let d_built = build_mock_replica(
        mock_cfg,
        &d_fabric,
        &d_layouts,
        &d_cache,
        16,
        4,
        ReplicaRole::Decode,
        Some(TierId::new("fast")),
        "d0",
    );
    let d_ep = link.endpoint("node-d", EndpointOpts::default()).unwrap();
    let d_addr = d_ep.addr();
    let mut node_d = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-d".into(),
            stream_config: StreamConfig {
                min_tokens: 1,
                flush: Duration::from_millis(5),
                first_token_immediate: true,
                max_retries: 0,
            },
            ..NodeMasterConfig::new(router_addr, "loopback:merge-d")
        },
        link.clone(),
        d_ep,
        d_fabric,
        d_layouts,
        &mt_pool,
        stream_lane,
        factory,
        Vec::new(),
        vec![d_built.spec],
    )
    .unwrap();

    register_nodes(&link, &mut router_svc, &mut [&mut node_p, &mut node_d]);
    let p_rid = node_p.replica_ids()[0];
    let d_rid = node_d.replica_ids()[0];
    let p_kv = node_p
        .local_to_global_region(keel_engine::RegionId(0))
        .unwrap();
    let p_ho = node_p
        .local_to_global_region(keel_engine::RegionId(1))
        .unwrap();
    let d_kv = node_d
        .local_to_global_region(keel_engine::RegionId(0))
        .unwrap();
    let d_ho = node_d
        .local_to_global_region(keel_engine::RegionId(1))
        .unwrap();
    let d_node_id = node_d.node_id().unwrap();
    let d_exports: Vec<keel_router::RegionExport> = [d_kv, d_ho]
        .iter()
        .enumerate()
        .flat_map(|(i, &rid)| {
            router_svc
                .router()
                .cluster()
                .region(rid)
                .unwrap()
                .exports
                .iter()
                .cloned()
                .map(move |mut e| {
                    e.kind = KindId(i as u16);
                    e
                })
        })
        .collect();

    let req_id = ReqId(888);
    let mut job = make_job(
        req_id.0,
        "mock-merge-bind",
        "fast",
        &domain,
        vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        3,
        ingress,
    );
    job.media_blobs.push(MediaBlobRef {
        worker_proc: link.name().into(),
        worker_ep: "pp-media".into(),
        worker_link_addr: None,
        blob_id: 1,
        media_id: [7u8; 16],
        compressed_bytes: 16,
        target_width: 2,
        target_height: 2,
        grid_h: 1,
        grid_w: 1,
    });
    job.media_spans.push(MediaSpanInput {
        start_token: 0,
        end_token: 2,
        media_id: [7u8; 16],
    });

    // Placement only. The subsequent bind must survive delayed image decoding.
    router_svc
        .endpoint()
        .send(
            p_addr,
            &keel_router::wire::PREPARE_VISION,
            keel_router::wire::PrepareVisionCmd {
                attempt: 1,
                trace_id: 0,
                role_generation: 0,
                overlap_gather: false,
                req_id,
                replica_id: p_rid,
                media_blobs: job.media_blobs.clone(),
            },
            SendOpts::default(),
        )
        .unwrap();

    // Wait for node_p to send DECODE_MEDIA RPC (while keeping reply deferred).
    let mut pending_media_resp = None;
    let media_dl = Instant::now() + Duration::from_secs(5);
    while pending_media_resp.is_none() {
        link.poll();
        node_p.poll();
        while let Some(ev) = media_ep.poll() {
            if let Incoming::Request(req) = ev
                && req.method() == DECODE_MEDIA.id()
            {
                let (_body, resp) = req.take(&DECODE_MEDIA).unwrap();
                pending_media_resp = Some(resp);
            }
        }
        assert!(
            Instant::now() < media_dl,
            "timed out waiting for DECODE_MEDIA"
        );
        thread::sleep(Duration::from_millis(2));
    }

    // 2. Send PrepareDecode to D, then FIRST full BindDecodeTarget + SECOND incremental
    // BindDecodeTarget (empty slot tables!) to P while P is still in pending_media_decodes.
    let d_page_slots: Vec<SlotRef> = (0..6)
        .map(|index| SlotRef {
            span: None,
            region: d_kv,
            index,
        })
        .collect();
    router_svc
        .endpoint()
        .send(
            d_addr,
            &PREPARE_DECODE,
            PrepareDecodeCmd {
                striped_kinds: Vec::new(),
                role_generation: 0,
                replica_id: d_rid,
                job: job.clone(),
                lease: LeaseId(8002),
                prefill_node: node_p.node_id().unwrap(),
                prefill_replica: p_rid,
                prefill_lease: LeaseId(8001),
                prompt_pages: 3,
                matched_pages: 0,
                prompt_usage: PromptUsage {
                    prompt_tokens: 10,
                    cached_tokens: 0,
                    best_candidate_tokens: 0,
                    physical_hit_pages: 0,
                    history_tokens: None,
                    continuation: None,
                },
                page_tables: vec![(KindId(0), d_page_slots.clone())],
                boundary_slots: Vec::new(),
                private_slots: vec![(
                    KindId(1),
                    SlotRef {
                        span: None,
                        region: d_ho,
                        index: 0,
                    },
                )],
                loads: Vec::new(),
                shared_tickets: Vec::new(),
                load_ticket: None,
                region_exports: Vec::new(),
                peer_addrs: Vec::new(),
                frontier_capture: false,
            },
            SendOpts::default(),
        )
        .unwrap();

    // First BindDecodeTarget carries D's slot tables and exports.
    router_svc
        .endpoint()
        .send(
            p_addr,
            &BIND_DECODE_TARGET,
            BindDecodeTargetCmd {
                striped_kinds: Vec::new(),
                prefill_lease: LeaseId(8001),
                req_id,
                replica_id: p_rid,
                decode_node: d_node_id,
                decode_replica: d_rid,
                decode_proc: link.name().into(),
                decode_ep: "node-d".into(),
                decode_link_addr: None,
                decode_lease: LeaseId(8002),
                skip_pages: 0,
                pre_transfer_up_to: 1,
                page_tables: vec![(KindId(0), d_page_slots)],
                tail_slots: vec![(
                    KindId(0),
                    SlotRef {
                        span: None,
                        region: d_kv,
                        index: 2,
                    },
                )],
                state_slots: vec![(
                    KindId(1),
                    SlotRef {
                        span: None,
                        region: d_ho,
                        index: 0,
                    },
                )],
                region_exports: d_exports,
                peer_addrs: vec![(d_node_id, "loopback:merge-d".into())],
            },
            SendOpts::default(),
        )
        .unwrap();

    // Second incremental BindDecodeTarget has empty slot tables and higher pre_transfer_up_to.
    router_svc
        .endpoint()
        .send(
            p_addr,
            &BIND_DECODE_TARGET,
            BindDecodeTargetCmd {
                striped_kinds: Vec::new(),
                prefill_lease: LeaseId(8001),
                req_id,
                replica_id: p_rid,
                decode_node: d_node_id,
                decode_replica: d_rid,
                decode_proc: link.name().into(),
                decode_ep: "node-d".into(),
                decode_link_addr: None,
                decode_lease: LeaseId(8002),
                skip_pages: 1,
                pre_transfer_up_to: 2,
                page_tables: Vec::new(),
                tail_slots: Vec::new(),
                state_slots: Vec::new(),
                region_exports: Vec::new(),
                peer_addrs: Vec::new(),
            },
            SendOpts::default(),
        )
        .unwrap();

    for _ in 0..10 {
        link.poll();
        node_p.poll();
        node_d.poll();
        thread::sleep(Duration::from_millis(2));
    }

    // 3. Reply to DECODE_MEDIA: P must apply the merged bind with preserved slot tables,
    // push KV + tail + state to D, and complete end-to-end streaming!
    pending_media_resp
        .unwrap()
        .reply(Ok(DecodeMediaReply {
            media_id: [7u8; 16],
            width: 2,
            height: 2,
            grid_h: 1,
            grid_w: 1,
            rgb8: vec![42u8; 12],
        }))
        .unwrap();

    let vision_dl = Instant::now() + Duration::from_secs(5);
    loop {
        link.poll();
        node_p.poll();
        if node_p.vision_ready(req_id, p_rid) {
            break;
        }
        assert!(Instant::now() < vision_dl, "waiting for Vision completion");
        thread::sleep(Duration::from_millis(1));
    }

    router_svc
        .endpoint()
        .send(
            p_addr,
            &RUN_PREFILL,
            RunPrefillCmd {
                snapshots: None,
                restore_pos: None,
                restore_plan: None,
                optional_frontier_loads: Vec::new(),
                optional_frontier_tier: None,
                frontier_capture: false,
                role_generation: 0,
                local: None,
                replica_id: p_rid,
                job: job.clone(),
                lease: LeaseId(8001),
                matched_pages: 0,
                page_tables: vec![(
                    KindId(0),
                    (0..4)
                        .map(|index| SlotRef {
                            span: None,
                            region: p_kv,
                            index,
                        })
                        .collect(),
                )],
                boundary_slots: Vec::new(),
                private_slots: vec![(
                    KindId(1),
                    SlotRef {
                        span: None,
                        region: p_ho,
                        index: 0,
                    },
                )],
                loads: Vec::new(),
                shared_tickets: Vec::new(),
                load_ticket: None,
                region_exports: Vec::new(),
                peer_addrs: Vec::new(),
                directive: PrefillRequestDirective::default(),
            },
            SendOpts::default(),
        )
        .unwrap();

    let mut open_streams: HashMap<keel_link::StreamId, StreamRx> = HashMap::new();
    let mut ended = false;
    let done_dl = Instant::now() + Duration::from_secs(10);
    while !(ended && node_p.is_drained() && node_d.is_drained()) {
        link.poll();
        router_svc.poll();
        node_p.poll();
        node_d.poll();
        while let Some(ev) = gw_ep.poll() {
            match ev {
                Incoming::StreamOpen(mut rx) => {
                    let h = rx.take_head(&RESPONSE_STREAM).unwrap();
                    assert_eq!(h.req_id, req_id);
                    open_streams.insert(rx.id(), rx);
                }
                Incoming::StreamItem { item, .. } => {
                    let _ = item.take(&RESPONSE_STREAM).unwrap();
                }
                Incoming::StreamEnd { stream, result } => {
                    open_streams.remove(&stream);
                    assert!(result.is_ok(), "merged bind stream failed: {result:?}");
                    ended = true;
                }
                _ => {}
            }
        }
        assert!(
            Instant::now() < done_dl,
            "timed out finishing merged pending_bind_targets"
        );
        thread::sleep(Duration::from_millis(2));
    }
    assert!(
        node_p.final_delta_push_count() > 0,
        "P must have pushed KV/tail/state using preserved slot tables from the first bind"
    );
    assert_eq!(node_d.handoff_commit_received_count(), 1);
    node_p.shutdown(false);
    node_d.shutdown(false);
}

#[test]
fn symmetric_profile_roundtrip_through_node_and_router() {
    exercise_profiles(None);
}

#[test]
fn unconfirmed_profile_never_publishes_a_role() {
    for fault in [
        "reject_profiles",
        "stale_profile_reply",
        "indeterminate_profile",
        "disconnect_on_profile",
    ] {
        exercise_profiles(Some(fault));
    }
}

fn exercise_profiles(fault: Option<&str>) {
    exercise_extents(fault, false, false, false)
}
#[test]
fn segmented_profiles_roundtrip() {
    for (decode, oom) in [(false, false), (true, false), (false, true), (true, true)] {
        exercise_extents(None, true, decode, oom);
    }
}
fn exercise_extents(fault: Option<&str>, segmented: bool, start_decode: bool, oom: bool) {
    use keel_engine_protocol::{ExecMode, StepShape, VISION_BATCH_V1};
    let cfg = MockConfig {
        max_seqs: 512,
        fail_extent_rank: oom.then_some(1),
        layer_planes: 4,
        layout: if segmented {
            keel_engine_protocol::KvLayout::LayerMajor
        } else {
            keel_engine_protocol::KvLayout::SlotMajor
        },
        ranks: if segmented { 2 } else { 1 },
        max_batch_tokens: 16384,
        has_boundary: false,
        has_handoff: true,
        extensions: keel_engine_protocol::ext::elastic_descriptors()
            .into_iter()
            .filter(|d| {
                d.name == "profile_activation" || (segmented && d.name.starts_with("kv_extent"))
            })
            .collect(),
        shapes: vec![StepShape {
            mode: ExecMode::Decode,
            member_count: 2,
            token_rows: 2,
            context_class: 0,
            spec_width: 0,
            variant: 0,
        }],
        ..Default::default()
    };
    let link = Link::new(LinkConfig {
        name: format!(
            "profile-roundtrip-{segmented}-{start_decode}-{oom}-{}",
            fault.unwrap_or("success")
        ),
        force_encode: true,
        ..Default::default()
    })
    .unwrap();
    let ep = link.endpoint("router", Default::default()).unwrap();
    let addr = ep.addr();
    let mut router = RouterEndpoint::new(
        Router::new(default_policy(), Default::default()),
        link.clone(),
        ep,
    );
    let fabric = Fabric::new(FabricConfig {
        name: format!(
            "profile-roundtrip-{segmented}-{start_decode}-{oom}-{}",
            fault.unwrap_or("success")
        ),
        ..Default::default()
    })
    .unwrap();
    let layouts = Arc::new(Layouts::default());
    let cache = Arc::new(LocalCache::new(Domain::of(&cfg.capabilities())));
    let hosts = if segmented {
        let caps = cfg.capabilities();
        vec![HostPoolAttachment {
            pool: HostPool::alloc_with_config(
                &fabric,
                cache.as_ref(),
                &layouts,
                &caps,
                &HostPoolConfig {
                    slots: 16,
                    handoff_staging_slots: 0,
                    align: 64,
                    ..Default::default()
                },
            )
            .unwrap(),
            tier: CacheTier::HostLocal,
            domain: CacheDomain::from_capabilities(&caps),
            slots_per_kind: vec![(KindId(0), 16)],
            handoff_staging_slots: 0,
            scope: keel_router::StorageScope::Local,
        }]
    } else {
        vec![]
    };
    let mut built = build_mock_replica(
        cfg,
        &fabric,
        &layouts,
        &cache,
        1024,
        512,
        if start_decode {
            ReplicaRole::Decode
        } else {
            ReplicaRole::Prefill
        },
        start_decode.then(|| TierId::new("fast")),
        "elastic",
    );
    let replica = &mut built.spec.replica;
    replica
        .component_mut::<keel_engine::MediaComponent>()
        .unwrap()
        .enable_reuse(1024, |_| Some(64));
    replica
        .initialize_profiles(start_decode, (16384, 256), (2048, 512), true)
        .unwrap();
    let pool = make_mt_pool();
    let mut node = NodeMaster::new(
        NodeMasterConfig::new(addr, "loopback:profile-roundtrip"),
        link.clone(),
        link.endpoint("node", Default::default()).unwrap(),
        fabric,
        layouts,
        &pool,
        pool.lane("stream").unwrap(),
        Arc::new(DummyOutputFactory::new(64)),
        hosts,
        vec![built.spec],
    )
    .unwrap();
    register_nodes(&link, &mut router, &mut [&mut node]);
    let id = node.replica_ids()[0];
    let workspace = router
        .router()
        .cluster()
        .replica(id)
        .unwrap()
        .workspace_pool;
    let verify = |node: &mut NodeMaster, router: &RouterEndpoint<_>, decode: bool| {
        let r = router.router().cluster().replica(id).unwrap();
        let expected = if decode && !oom { 1024 } else { 512 };
        assert_eq!(
            node.replica(id).unwrap().kv_pool().every_page_slots(),
            expected
        );
        assert_eq!(router.router().cache().workspace_page_budget(r), expected);
        assert_eq!(r.load.free_kv_slots, expected);
        let (stats, _) = node
            .replica_mut(id)
            .unwrap()
            .engine_client_mut()
            .unwrap()
            .ext_call("pool_stats", Value::Null, &[])
            .unwrap();
        assert_eq!(stats["mapped_extents"], if decode && !oom { 2 } else { 0 });
    };
    if segmented {
        verify(&mut node, &router, start_decode);
    }
    for (generation, role) in if start_decode {
        vec![(1, ReplicaRole::Prefill), (2, ReplicaRole::Decode)]
    } else {
        vec![
            (1, ReplicaRole::Decode),
            (2, ReplicaRole::Prefill),
            (3, ReplicaRole::Decode),
        ]
    } {
        let decode = role == ReplicaRole::Decode;
        if decode && !segmented {
            // Keep an idle embedding across release, including after D -> P.
            fn media(
                node: &mut NodeMaster,
                id: keel_router::ReplicaId,
            ) -> &mut keel_engine::MediaComponent {
                node.replica_mut(id)
                    .unwrap()
                    .component_mut::<keel_engine::MediaComponent>()
                    .unwrap()
            }
            media(&mut node, id)
                .reserve(
                    47,
                    vec![keel_engine::MediaPixels {
                        media_id: [3; 16],
                        width: 16,
                        height: 16,
                        grid_h: 1,
                        grid_w: 1,
                        rgb8: vec![3; 768],
                    }],
                )
                .unwrap();
            let deadline = Instant::now() + Duration::from_secs(2);
            while !media(&mut node, id).ready(47).unwrap() {
                link.poll();
                router.poll();
                node.poll();
                assert!(Instant::now() < deadline);
            }
            media(&mut node, id).release(47);
            assert!(media(&mut node, id).reserve_cached(48, vec![[3; 16]]));
            media(&mut node, id).release(48);
        }
        // The role receipt and the Online heartbeat travel independently.
        let deadline = Instant::now() + Duration::from_secs(2);
        while router.router().cluster().replica(id).unwrap().draining {
            link.poll();
            router.poll();
            node.poll();
            assert!(Instant::now() < deadline);
        }
        let held = if segmented && !decode && !oom {
            let (cluster, cache) = router.router_mut().cluster_and_cache_mut();
            let replica = cluster.replica(id).unwrap();
            let keys = [PageKey(101)];
            let mut req = keel_router::cache::AdmitParams {
                domain: &replica.domain,
                workspace,
                dst_node: replica.node_id,
                keys: &[],
                max_use_pages: 0,
                need_boundary: &[],
                total_pages: 512,
                private_slots: &[],
                snapshots: None,
                accounted_pages: 0,
            };
            let base = cache.admit(cluster, &req, |_, _| None).unwrap();
            req.total_pages = 1;
            req.keys = &keys;
            let tail = cache.admit(cluster, &req, |_, _| None).unwrap();
            assert_eq!(tail.page_tables[0].1[0].index, 512);
            cache.seal(tail.lease, keys[0], &[]).unwrap();
            cache.release(base.lease).unwrap();
            Some((tail.lease, replica.workspace_regions[0]))
        } else {
            None
        };
        let scenario = if segmented {
            json!({})
        } else if let Some(key) = fault {
            json!({(key): true})
        } else if generation == 3 {
            json!({"profile_delay": {"secs": 1, "nanos": 0}})
        } else {
            json!({"profile_delay":{"secs":0,"nanos":300000000},"fail_next_profile":generation==1})
        };
        node.replica_mut(id)
            .unwrap()
            .engine_client_mut()
            .unwrap()
            .ext_call("mock_scenario", scenario, &[])
            .unwrap();
        router
            .router_mut()
            .request_role_change(keel_router::wire::AdminReplicaRoleReq {
                restart: false,
                replica_id: id,
                role,
                expected_generation: generation - 1,
                tier: decode.then(|| TierId::new("fast")),
            })
            .unwrap();
        if let Some((lease, rid)) = held {
            let g = router.router().cache().mapping_generation(rid).unwrap();
            assert!(!router.router().cache().extent_drained(rid, g));
            for _ in 0..4 {
                link.poll();
                router.poll();
                node.poll();
            }
            assert_eq!(node.replica(id).unwrap().kv_pool().every_page_slots(), 1024);
            router.router_mut().cache_mut().release(lease).unwrap();
        }
        let start = Instant::now();
        let mut polls = 0;
        let mut pending_polls = 0;
        let mut saw_base = false;
        loop {
            link.poll();
            router.poll();
            let r = router.router().cluster().replica(id).unwrap();
            if segmented && decode && r.role_generation == generation && !saw_base {
                assert_eq!(r.role, ReplicaRole::Decode);
                assert_eq!(r.load.free_kv_slots, 512);
                assert_eq!(router.router().cache().workspace_page_budget(r), 512);
                assert!(r.pending_role.is_none());
                saw_base = true;
            }
            node.poll();
            polls += 1;
            if node.replica(id).unwrap().profile_change_pending() {
                pending_polls += 1;
                if !segmented && generation == 3 && pending_polls == 4 {
                    node.drain_all();
                    assert!(!node.is_drained());
                }
            }
            if polls == 2 {
                let r = router.router().cluster().replica(id).unwrap();
                let empty = keel_router::wire::SetReplicaRoleCmd {
                    kv_extent_action: None,
                    updated_region_exports: vec![],
                    active_slots_per_kind: vec![],
                    restart: false,
                    node_id: r.node_id,
                    replica_id: id,
                    incarnation: router
                        .router()
                        .cluster()
                        .node(r.node_id)
                        .unwrap()
                        .incarnation,
                    generation,
                    role,
                    tier: decode.then(|| TierId::new("fast")),
                    extra_config_json: None,
                    capabilities: None,
                    receipt: None,
                };
                router.router_mut().on_replica_role_applied(&empty);
                assert_eq!(
                    router
                        .router()
                        .cluster()
                        .replica(id)
                        .unwrap()
                        .role_generation,
                    generation - 1
                );
            }
            let r = router.router().cluster().replica(id).unwrap();
            if let Some(key) = fault {
                assert_eq!(r.role_generation, 0, "{key}");
                assert_eq!(r.role, ReplicaRole::Prefill);
                if !r.healthy && r.pending_role.is_none() {
                    assert!(matches!(
                        node.replica(id).unwrap().recovery_status(),
                        keel_engine::RecoveryStatus::Quarantined(_)
                    ));
                    node.shutdown(false);
                    return;
                }
                assert!(start.elapsed() < Duration::from_secs(5), "{key}");
                thread::sleep(Duration::from_millis(2));
                continue;
            }
            if r.role_generation == generation {
                assert_eq!(r.role, role);
                if segmented {
                    if decode {
                        assert!(saw_base);
                        if node.replica(id).unwrap().kv_pool().expansion_pending()
                            || (!oom && r.load.free_kv_slots != 1024)
                        {
                            assert!(
                                start.elapsed() < Duration::from_secs(5),
                                "expansion did not settle"
                            );
                            continue;
                        }
                    }
                    verify(&mut node, &router, decode);
                    if let Some((_, rid)) = held {
                        let cache = router.router().cache();
                        assert!(cache.extent_drained(rid, cache.mapping_generation(rid).unwrap()));
                        let prefix = cache.query_prefix(
                            &r.domain,
                            &[PageKey(101)],
                            &[],
                            Some(&r.workspace_regions),
                        );
                        assert_eq!((prefix.usable_pages, prefix.local_pages), (1, 0));
                    }
                }
                assert_eq!(r.workspace_pool, workspace);
                assert_eq!(r.capabilities.has_feature(VISION_BATCH_V1), !decode);
                assert_eq!(
                    r.capabilities.max_batch_tokens,
                    if decode { 2048 } else { 16384 }
                );
                assert_eq!(r.capabilities.max_seqs, if decode { 512 } else { 256 });
                assert_eq!(r.capabilities.supports_mode(ExecMode::Decode), decode);
                assert_eq!(r.capabilities.supports_mode(ExecMode::Prefill), !decode);
                assert_eq!(
                    r.registration
                        .as_ref()
                        .unwrap()
                        .captured_shapes
                        .as_ref()
                        .unwrap()
                        .len(),
                    usize::from(decode)
                );
                assert_eq!(
                    node.replica(id).unwrap().free_seq_slots(),
                    r.capabilities.max_seqs
                );
                break;
            }
            assert_ne!(r.role, role);
            assert!(r.pending_role.is_some() && r.healthy);
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "activation did not commit"
            );
            thread::sleep(Duration::from_millis(2));
        }
        if segmented {
            continue;
        }
        assert!(pending_polls > 10);
        if generation == 3 {
            assert!(node.is_node_draining());
            assert!(start.elapsed() >= Duration::from_secs(1));
        }
        if generation == 1 {
            assert!(start.elapsed() >= Duration::from_millis(600));
        }
    }

    if segmented && !start_decode && !oom {
        use keel_router::wire::{AdminReplicaRoleReq, KvExtentExpanded};
        let cluster = router.router().cluster();
        let r = cluster.replica(id).unwrap();
        let region = r.workspace_regions[0];
        let mut update = KvExtentExpanded {
            node_id: r.node_id,
            incarnation: cluster.node(r.node_id).unwrap().incarnation,
            replica_id: id,
            replica_epoch: r.replica_epoch,
            role_generation: 5,
            mapping_gen: 0,
            active_slots_per_kind: node.replica(id).unwrap().kv_pool().extent_slots(false),
            updated_region_exports: cluster.region(region).unwrap().exports.clone(),
        };
        for generation in 4..=6 {
            let decode = generation == 5;
            router
                .router_mut()
                .request_role_change(AdminReplicaRoleReq {
                    replica_id: id,
                    expected_generation: generation - 1,
                    restart: false,
                    role: if decode {
                        ReplicaRole::Decode
                    } else {
                        ReplicaRole::Prefill
                    },
                    tier: decode.then(|| TierId::new("fast")),
                })
                .unwrap();
            if generation == 6 {
                // The correct update crossed a shrink request on the control link.
                router.router_mut().on_kv_extent_expanded(&update);
                assert_eq!(
                    router
                        .router()
                        .cluster()
                        .replica(id)
                        .unwrap()
                        .load
                        .free_kv_slots,
                    512
                );
            }
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                link.poll();
                router.poll();
                let r = router.router().cluster().replica(id).unwrap();
                if r.role_generation == generation && !r.draining {
                    break;
                }
                if r.role_generation != generation {
                    node.poll();
                }
                assert!(Instant::now() < deadline);
                std::thread::yield_now();
            }
            let meta = router.router().cluster().region(region).unwrap();
            if decode {
                assert!(node.replica(id).unwrap().kv_pool().expansion_pending());
                assert_eq!(node.replica(id).unwrap().kv_pool().every_page_slots(), 512);
                let g = router.router().cache().mapping_generation(region).unwrap();
                update.mapping_gen = meta.exports[0].mapping_generation.max(g) + 1;
                for rank in &mut update.updated_region_exports {
                    rank.mapping_generation = update.mapping_gen;
                }
                for case in 0..6 {
                    let mut stale = update.clone();
                    match case {
                        0 => stale.role_generation -= 1,
                        1 => stale.replica_epoch += 1,
                        2 => stale.mapping_gen += 1,
                        3 => stale.incarnation.0 += 1,
                        4 => {
                            stale.updated_region_exports.pop();
                        }
                        _ => stale.active_slots_per_kind[0] = 512,
                    }
                    router.router_mut().on_kv_extent_expanded(&stale);
                    assert!(router.router().cache().extent_drained(region, g));
                }
                // Admission is already live while the owning node has not polled the worker.
                let (cluster, cache) = router.router_mut().cluster_and_cache_mut();
                let r = cluster.replica(id).unwrap();
                let base = cache
                    .admit(
                        cluster,
                        &keel_router::cache::AdmitParams {
                            domain: &r.domain,
                            workspace,
                            dst_node: r.node_id,
                            keys: &[],
                            max_use_pages: 0,
                            need_boundary: &[],
                            total_pages: 1,
                            private_slots: &[],
                            snapshots: None,
                            accounted_pages: 0,
                        },
                        |_, _| None,
                    )
                    .unwrap();
                assert!(base.page_tables[0].1[0].index < 512);
                cache.release(base.lease).unwrap();
            } else if generation == 6 {
                assert!(meta.exports[0].mapping_generation > update.mapping_gen);
                assert!(!node.replica(id).unwrap().kv_pool().expansion_pending());
                router.router_mut().on_kv_extent_expanded(&update);
                verify(&mut node, &router, false);
            }
        }

        // Hold the first full receipt behind an administrative drain. The
        // following heartbeat must recover it without another profile switch.
        for (generation, tier) in [(7, "fast"), (8, ""), (9, "fast"), (10, "slow")] {
            let decode = !tier.is_empty();
            router
                .router_mut()
                .request_role_change(AdminReplicaRoleReq {
                    replica_id: id,
                    expected_generation: generation - 1,
                    restart: false,
                    role: if decode {
                        ReplicaRole::Decode
                    } else {
                        ReplicaRole::Prefill
                    },
                    tier: decode.then(|| TierId::new(tier)),
                })
                .unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                link.poll();
                router.poll();
                let rep = router.router().cluster().replica(id).unwrap();
                if rep.role_generation == generation && !rep.draining {
                    break;
                }
                if rep.role_generation != generation {
                    node.poll();
                }
                assert!(Instant::now() < deadline, "waiting for role {generation}");
            }
            if generation == 9 {
                // Change only the tier while the replica still owns the worker.
                assert!(node.replica(id).unwrap().kv_pool().expansion_pending());
                continue;
            }
            if generation == 7 {
                router
                    .router_mut()
                    .cluster_mut()
                    .replica_mut(id)
                    .unwrap()
                    .admin_draining = true;
                while node.replica(id).unwrap().kv_pool().expansion_pending() {
                    node.poll();
                    assert!(Instant::now() < deadline);
                }
                link.poll();
                router.poll();
                assert_eq!(node.replica(id).unwrap().kv_pool().every_page_slots(), 1024);
                assert_eq!(
                    router
                        .router()
                        .cluster()
                        .replica(id)
                        .unwrap()
                        .load
                        .free_kv_slots,
                    512
                );
                router
                    .router_mut()
                    .cluster_mut()
                    .replica_mut(id)
                    .unwrap()
                    .admin_draining = false;
            }
            while decode
                && router
                    .router()
                    .cluster()
                    .replica(id)
                    .unwrap()
                    .load
                    .free_kv_slots
                    != 1024
            {
                link.poll();
                router.poll();
                node.poll();
                assert!(
                    Instant::now() < deadline,
                    "missing full receipt at role {generation}"
                );
                thread::sleep(Duration::from_millis(1));
            }
            verify(&mut node, &router, decode);
        }
        node.reregister().unwrap();
        let until = Instant::now() + Duration::from_secs(5);
        while !node.is_registered() {
            link.poll();
            router.poll();
            node.poll();
            assert_eq!(node.registration_error(), None);
            assert!(Instant::now() < until);
        }
        let new_id = node.replica_ids()[0];
        assert_ne!(new_id, id);
        let r = router.router().cluster().replica(new_id).unwrap();
        assert_eq!(r.role, ReplicaRole::Decode);
        assert_eq!(r.tier, Some(TierId::new("slow")));
        assert_eq!(router.router().cache().workspace_page_budget(r), 1024);
        let b = &router.router().resources()[&new_id];
        assert_eq!((b.base_role, &b.base_tier), (ReplicaRole::Prefill, &None));
    }
}

#[test]
fn hybrid_runs_one_local_lease_and_switches_roles_after_drain() {
    hybrid_lifecycle(false);
}

#[test]
fn supervised_slave_reloads_after_drain_then_recovers_after_crash() {
    hybrid_lifecycle(true);
}

fn hybrid_lifecycle(restart: bool) {
    use keel_router::wire::AdminReplicaRoleReq;

    let fabric_name = if restart {
        "hybrid-restart"
    } else {
        "hybrid-role"
    };
    let cfg = MockConfig {
        model_id: "hybrid".into(),
        page_tokens: 4,
        vocab_size: 64,
        max_seqs: 4,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        ..MockConfig::default()
    };
    let link = Link::new(LinkConfig {
        name: "hybrid-cluster".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let addr = router_ep.addr();
    let mut router = RouterEndpoint::new(
        Router::new(
            default_policy(),
            RouterConfig {
                reject_when_no_healthy_replicas: true,
                ..RouterConfig::default()
            },
        ),
        link.clone(),
        router_ep,
    );
    let mut gw = link.endpoint("gateway", EndpointOpts::default()).unwrap();
    let pool = make_mt_pool();
    let fabric = Fabric::new(FabricConfig {
        name: fabric_name.into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let layouts = Arc::new(Layouts::default());
    let cache = Arc::new(LocalCache::new(Domain::of(&cfg.capabilities())));
    let client = if restart {
        let mut spawn =
            keel_engine_protocol::SpawnConfig::new(keel_engine_mock::mock_binary_path());
        spawn.args = vec!["--config-json".into(), serde_json::to_string(&cfg).unwrap()];
        EngineClient::spawn_supervised(spawn).unwrap()
    } else {
        spawn_mock_engine_client(cfg.clone())
    };
    let mut pid = client.child_id();
    let built = build_client_replica(
        client,
        &fabric,
        &layouts,
        &cache,
        64,
        1,
        ReplicaRole::Hybrid,
        Some(TierId::new("fast")),
        "h0",
    );
    let mut node = NodeMaster::new(
        NodeMasterConfig::new(addr, format!("loopback:{fabric_name}")),
        link.clone(),
        link.endpoint("node", EndpointOpts::default()).unwrap(),
        fabric,
        layouts,
        &pool,
        pool.lane("stream").unwrap(),
        Arc::new(DummyOutputFactory::new(64)),
        vec![],
        vec![built.spec],
    )
    .unwrap();
    register_nodes(&link, &mut router, &mut [&mut node]);
    let id = node.replica_ids()[0];
    let tier = TierId::new("fast");
    let change = |role: ReplicaRole, expected_generation| AdminReplicaRoleReq {
        restart,
        replica_id: id,
        role,
        expected_generation,
        tier: role.can_decode().then(|| tier.clone()),
    };
    if !restart {
        let mut unsupported = change(ReplicaRole::Prefill, 0);
        unsupported.restart = true;
        assert!(
            router
                .router_mut()
                .request_role_change(unsupported)
                .is_err()
        );
    }
    let original_pool = router
        .router()
        .cluster()
        .replica(id)
        .unwrap()
        .workspace_pool;
    // Two concurrent local requests fit even with only one Handoff slot.
    for req in 1..=2 {
        let job = make_job(
            req,
            "hybrid",
            "fast",
            &built.domain,
            (1..=10).collect(),
            if req == 1 { 1 } else { 7 },
            IngressReturn {
                proc_name: link.name().into(),
                ep_id: gw.id().0,
                link_addr: None,
            },
        );
        assert!(router.router_mut().submit_job(job).accepted);
    }
    router.poll();
    assert_eq!(router.router().active_count(), 2);
    assert_eq!(
        router
            .router_mut()
            .request_role_change(change(ReplicaRole::Prefill, 0)),
        Ok(1)
    );
    assert_eq!(router.router().cluster().prefill_replicas().count(), 0);
    assert_eq!(
        router
            .router()
            .cluster()
            .decode_replicas_in_tier(&tier)
            .count(),
        0
    );
    let mut opened = HashMap::new();
    let mut outputs = HashMap::<ReqId, Vec<u8>>::new();
    let mut ended = 0;
    let timeout = Instant::now() + Duration::from_secs(10);
    loop {
        link.poll();
        router.poll();
        node.poll();
        assert_eq!(router.router().decode_queue_len(), 0);
        while let Some(ev) = gw.poll() {
            match ev {
                Incoming::StreamOpen(mut rx) => {
                    let head = rx.take_head(&RESPONSE_STREAM).unwrap();
                    assert_eq!(head.status_code, 200);
                    opened.insert(rx.id(), (head.req_id, rx));
                }
                Incoming::StreamItem { stream, item, .. } => {
                    let chunk = item.take(&RESPONSE_STREAM).unwrap();
                    outputs
                        .entry(opened[&stream].0)
                        .or_default()
                        .extend(chunk.payload);
                }
                Incoming::StreamEnd { stream, result } => {
                    result.unwrap();
                    opened.remove(&stream);
                    ended += 1;
                }
                Incoming::Message(env) => panic!("unexpected failure {:?}", env.method()),
                _ => {}
            }
        }
        let rep = router.router().cluster().replica(id).unwrap();
        if router.router().active_count() != 0 {
            assert_eq!(rep.role, ReplicaRole::Hybrid);
        }
        // The role ACK and the heartbeat reopening admission arrive independently.
        if ended == 2 && rep.role_generation == 1 && !rep.is_draining() {
            assert_eq!(rep.role, ReplicaRole::Prefill);
            assert_eq!(rep.workspace_pool, original_pool);
            break;
        }
        assert!(Instant::now() < timeout, "ended={ended}, replica={rep:?}");
        thread::sleep(Duration::from_millis(1));
    }
    let admin = router.router().admin_cluster_status();
    let completed = admin
        .group_load
        .iter()
        .find(|g| g.model_id == "hybrid" && g.tier == tier)
        .unwrap();
    assert_eq!(
        (completed.completed_generations, completed.generated_tokens),
        (2, 8)
    );
    assert_eq!(
        (completed.active_prefills, completed.active_decodes),
        (0, 0)
    );
    for (req, expected) in [(1, 1), (2, 7)] {
        let text = std::str::from_utf8(&outputs[&ReqId(req)]).unwrap();
        assert!(text.contains("[DONE]"));
        let usage = text
            .lines()
            .filter_map(|line| serde_json::from_str::<Value>(line.strip_prefix("data: ")?).ok())
            .find_map(|v| v.get("usage").filter(|u| !u.is_null()).cloned())
            .unwrap();
        assert_eq!(usage["prompt_tokens"], 10);
        assert_eq!(usage["completion_tokens"], expected);
    }
    assert_eq!(node.handoff_commit_received_count(), 0);
    assert_eq!(node.final_delta_push_count(), 0);
    assert!(
        router
            .router_mut()
            .request_role_change(change(ReplicaRole::Decode, 0))
            .is_err()
    );
    for (generation, role) in [(2, ReplicaRole::Decode), (3, ReplicaRole::Hybrid)] {
        router
            .router_mut()
            .request_role_change(change(role, generation - 1))
            .unwrap();
        while {
            let rep = router.router().cluster().replica(id).unwrap();
            rep.role_generation < generation || rep.is_draining()
        } {
            link.poll();
            router.poll();
            node.poll();
            assert!(Instant::now() < timeout);
        }
        let cluster = router.router().cluster();
        assert_eq!(
            cluster.prefill_replicas().count(),
            usize::from(role.can_prefill())
        );
        assert_eq!(cluster.decode_replicas_in_tier(&tier).count(), 1);
        assert_eq!(cluster.replica(id).unwrap().workspace_pool, original_pool);
        if restart {
            let client = node.replica_mut(id).unwrap().engine_client_mut().unwrap();
            assert_ne!(client.child_id(), pid);
            pid = client.child_id();
            let stats = client.ext_call("pool_stats", Value::Null, &[]).unwrap().0;
            assert_eq!(stats["pools"], 2);
            assert_eq!(stats["prepare_count"], 1);
        }
    }
    if restart {
        let client = node.replica_mut(id).unwrap().engine_client_mut().unwrap();
        client
            .ext_call("inject_crash_after", json!({"tickets": 1}), &[])
            .unwrap();
        let original_regions = router
            .router()
            .cluster()
            .replica(id)
            .unwrap()
            .workspace_regions
            .clone();
        let ep_id = gw.id().0;
        let submit = |req| {
            make_job(
                req,
                "hybrid",
                "fast",
                &built.domain,
                (1..=10).collect(),
                5,
                IngressReturn {
                    proc_name: link.name().into(),
                    ep_id,
                    link_addr: None,
                },
            )
        };
        assert!(router.router_mut().submit_job(submit(30)).accepted);
        loop {
            link.poll();
            router.poll();
            node.poll();
            while gw.poll().is_some() {}
            let replica = router.router().cluster().replica(id).unwrap();
            let new_pid = node
                .replica_mut(id)
                .unwrap()
                .engine_client_mut()
                .and_then(|c| c.child_id());
            if new_pid.is_some()
                && new_pid != pid
                && replica.healthy
                && router.router().active_count() == 0
            {
                assert_eq!(replica.workspace_regions, original_regions);
                assert_eq!(replica.role_generation, 3);
                break;
            }
            assert!(
                Instant::now() < timeout,
                "stuck during recovery: {:?}",
                node.replica(id).unwrap().recovery_status()
            );
            thread::sleep(Duration::from_millis(1));
        }

        assert!(router.router_mut().submit_job(submit(31)).accepted);
        let mut response: Vec<u8> = Vec::new();
        let mut done = false;
        while !done || router.router().active_count() != 0 {
            link.poll();
            router.poll();
            node.poll();
            while let Some(ev) = gw.poll() {
                match ev {
                    Incoming::StreamOpen(mut rx) => {
                        let head = rx.take_head(&RESPONSE_STREAM).unwrap();
                        opened.insert(rx.id(), (head.req_id, rx));
                    }
                    Incoming::StreamItem { stream, item, .. } => {
                        let chunk = item.take(&RESPONSE_STREAM).unwrap();
                        if opened.get(&stream).is_some_and(|s| s.0 == ReqId(31)) {
                            response.extend(chunk.payload);
                        }
                    }
                    Incoming::StreamEnd { stream, result }
                        if opened.remove(&stream).is_some_and(|s| s.0 == ReqId(31)) =>
                    {
                        result.unwrap();
                        done = true;
                    }
                    _ => {}
                }
            }
            assert!(
                Instant::now() < timeout,
                "request did not finish after restart"
            );
            thread::sleep(Duration::from_millis(1));
        }
        assert!(std::str::from_utf8(&response).unwrap().contains("[DONE]"));

        // A connected but non-progressing slave must also be fenced and replaced.
        let replica = node.replica_mut(id).unwrap();
        replica.set_progress_timeouts(keel_engine::ProgressTimeouts {
            prefill: Duration::from_millis(25),
            decode: Duration::from_millis(25),
            auxiliary: Duration::from_millis(25),
        });
        let client = replica.engine_client_mut().unwrap();
        pid = client.child_id();
        keel_engine_mock::MockScenario {
            hold_completions: true,
            ..Default::default()
        }
        .apply(client)
        .unwrap();
        assert!(router.router_mut().submit_job(submit(32)).accepted);
        loop {
            link.poll();
            router.poll();
            node.poll();
            while gw.poll().is_some() {}
            let new_pid = node
                .replica_mut(id)
                .unwrap()
                .engine_client_mut()
                .and_then(|c| c.child_id());
            let r = router.router().cluster().replica(id).unwrap();
            if new_pid.is_some()
                && new_pid != pid
                && r.healthy
                && router.router().active_count() == 0
            {
                assert_eq!(r.workspace_pool, original_pool);
                break;
            }
            assert!(Instant::now() < timeout, "stalled slave remains attached");
            thread::sleep(Duration::from_millis(1));
        }

        let replica = node.replica_mut(id).unwrap();
        replica.set_recovery_policy(keel_engine::RecoveryPolicy {
            attempts: 2,
            initial_backoff: Duration::from_millis(1),
            ..Default::default()
        });
        replica.set_restart_profile(move |_, spawn| {
            let mut incompatible = cfg.clone();
            incompatible.page_tokens *= 2;
            spawn.args[1] = serde_json::to_string(&incompatible).unwrap();
        });
        router
            .router_mut()
            .request_role_change(change(ReplicaRole::Hybrid, 3))
            .unwrap();
        loop {
            link.poll();
            router.poll();
            node.poll();
            if let keel_engine::RecoveryStatus::Quarantined(reason) =
                node.replica(id).unwrap().recovery_status()
            {
                assert!(reason.contains("incompatible"));
                if !router.router().cluster().replica(id).unwrap().healthy {
                    assert_eq!(
                        router
                            .router()
                            .cluster()
                            .replica(id)
                            .unwrap()
                            .role_generation,
                        3
                    );
                    break;
                }
            }
            assert!(
                Instant::now() < timeout,
                "incompatible replacement was not quarantined"
            );
            thread::sleep(Duration::from_millis(1));
        }
    }
    node.shutdown(false);
}

#[test]
fn mixed_cluster_native_and_managed_generation() {
    exercise_mixed_fleet(None, 4, false);
    exercise_mixed_fleet(None, 1, false);
}

#[test]
fn connector_failures_settle_service_once_and_fence_ambiguous_activation() {
    use keel_engine_protocol::TransferOp::*;
    for op in [
        ReserveRead,
        ReserveWrite,
        Execute,
        Import,
        Activate,
        Release,
    ] {
        exercise_mixed_fleet(Some(op), 4, false);
    }
}

#[test]
fn declined_consumer_after_activation_releases_the_committed_grant() {
    exercise_mixed_fleet(None, 4, true);
}

fn exercise_mixed_fleet(
    fault: Option<keel_engine_protocol::TransferOp>,
    budget: u32,
    reject_consumer: bool,
) {
    use keel_engine::{EngineSession, RequestReplica, RestartMode};
    use keel_engine_protocol::SchedulerOwner;
    use keel_router::wire::ResourceSnapshot;
    let fabric_name = format!("mixed-node-{fault:?}-{budget}-{reject_consumer}");
    let cfg = MockConfig {
        model_id: "hybrid".into(),
        page_tokens: 4,
        vocab_size: 64,
        max_seqs: 4,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        ..MockConfig::default()
    };
    let link = Link::new(LinkConfig {
        name: "mixed-cluster".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let addr = router_ep.addr();
    let mut router = RouterEndpoint::new(
        Router::new(
            default_policy(),
            RouterConfig {
                reject_when_no_healthy_replicas: true,
                ..RouterConfig::default()
            },
        ),
        link.clone(),
        router_ep,
    );
    let mut gw = link.endpoint("gateway", EndpointOpts::default()).unwrap();
    let pool = make_mt_pool();
    let fabric = Fabric::new(FabricConfig {
        name: fabric_name.clone(),
        ..FabricConfig::default()
    })
    .unwrap();
    let layouts = Arc::new(Layouts::default());
    let cache = Arc::new(LocalCache::new(Domain::of(&cfg.capabilities())));

    let built = build_mock_replica(
        cfg.clone(),
        &fabric,
        &layouts,
        &cache,
        64,
        4,
        ReplicaRole::Hybrid,
        Some(TierId::new("step")),
        "step",
    );
    let mut node = NodeMaster::new(
        NodeMasterConfig::new(addr, format!("loopback:{fabric_name}")),
        link.clone(),
        link.endpoint("node", EndpointOpts::default()).unwrap(),
        fabric.clone(),
        layouts.clone(),
        &pool,
        pool.lane("stream").unwrap(),
        Arc::new(DummyOutputFactory::new(64)),
        vec![],
        vec![built.spec],
    )
    .unwrap();
    for (name, leased, role, tier) in [
        ("private", false, ReplicaRole::Hybrid, Some("private")),
        ("leased", true, ReplicaRole::Hybrid, Some("leased")),
        ("producer", true, ReplicaRole::Prefill, None),
        ("consumer", true, ReplicaRole::Decode, Some("split")),
    ] {
        let cfg = MockConfig {
            request_mode: true,
            leased,
            exact_resume: leased,
            max_seqs: 2,
            fail_transfer: fault,
            ..cfg.clone()
        };
        let wire = cfg.spawn(keel_engine_mock::mock_binary_path()).unwrap();
        let plan =
            keel_engine::select_plan(wire.offer(), SchedulerOwner::Request, RestartMode::Disabled)
                .unwrap();
        let session =
            EngineSession::bind(wire, plan, &fabric, &layouts, None, &KvPoolSpec::default())
                .unwrap();
        assert!(session.kv_pool.is_none() && session.cache.is_none());
        let mut driver = RequestReplica::new(session).unwrap();
        if reject_consumer && name == "consumer" {
            use keel_engine::ReplicaRuntime;
            driver.try_accept(keel_engine::Command::Drain).unwrap();
        }
        node.add_request_runtime(
            name.to_owned(),
            role,
            tier.map(TierId::new),
            Box::new(driver),
        )
        .unwrap();
    }
    register_nodes(&link, &mut router, &mut [&mut node]);
    assert_eq!(node.replica_ids().len(), 5);
    if fault.is_none() && !reject_consumer && budget == 4 {
        let original = node.replica_ids();
        node.reregister().unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !node.is_registered() {
            link.poll();
            router.poll();
            node.poll();
            assert_eq!(node.registration_error(), None);
            assert!(Instant::now() < deadline, "mixed fleet did not re-register");
        }
        let current = node.replica_ids();
        assert_eq!(current.len(), 5);
        assert!(current.iter().all(|id| !original.contains(id)));
    }
    assert_eq!(router.router().cluster().all_replicas().count(), 1);
    assert_eq!(router.router().cluster_info().local_routes.len(), 3);
    let private = node
        .replica_ids()
        .into_iter()
        .find(|&id| {
            router.router().registration(id).unwrap().cache.authority
                == keel_engine_protocol::CacheAuthority::Private
        })
        .unwrap();
    let sample = |incarnation, sequence, active_requests| keel_router::wire::ReplicaReport {
        replica: private,
        event: keel_router::wire::RuntimeReport::Pressure(keel_engine_protocol::PressureSample {
            incarnation,
            sequence,
            interval_ms: 1000,
            active_requests,
            queued_requests: 0,
            throttle_state: keel_engine_protocol::ThrottleState::Normal,
            queued_tokens: 0,
            active_tokens: 0,
            free_blocks: None,
            free_bytes: None,
            ext: vec![],
        }),
    };
    router.router_mut().on_replica_report(sample(9, 2, 0));
    router.router_mut().on_replica_report(sample(9, 1, 2));
    router.router_mut().on_replica_report(sample(8, 99, 2));
    assert_eq!(router.router().available_permits(private), Some(2));
    let request = make_job(
        90,
        "hybrid",
        "private",
        &built.domain,
        vec![2, 3],
        1,
        IngressReturn {
            proc_name: link.name().into(),
            ep_id: gw.id().0,
            link_addr: None,
        },
    );
    assert!(router.router_mut().submit_job(request.clone()).accepted);
    assert!(!router.router_mut().submit_job(request).accepted);
    assert_eq!(router.router().available_permits(private), Some(1));
    router.router_mut().cancel_job(ReqId(90));
    router.router_mut().cancel_job(ReqId(90));
    assert_eq!(router.router().available_permits(private), Some(2));
    for (i, tier) in ["step", "private", "leased", "split"]
        .into_iter()
        .enumerate()
    {
        let mut job = make_job(
            i as u64 + 1,
            "hybrid",
            tier,
            &built.domain,
            vec![2, 3, 4, 5],
            budget,
            IngressReturn {
                proc_name: link.name().into(),
                ep_id: gw.id().0,
                link_addr: None,
            },
        );
        if i != 0 {
            job.page_keys.clear();
        }
        job.sampling.seed = 42;
        assert!(router.router_mut().submit_job(job).accepted);
    }
    let mut opened = HashMap::new();
    let mut ended = 0;
    let mut failures = 0;
    let mut streams: HashMap<ReqId, Vec<u8>> = HashMap::new();
    let until = Instant::now() + Duration::from_secs(10);
    // An ambiguous activation or release retains the physical grant after
    // the router has failed its logical request. Only the ordinary paths drain.
    let quarantined = matches!(
        fault,
        Some(
            keel_engine_protocol::TransferOp::Activate | keel_engine_protocol::TransferOp::Release
        )
    );
    while ended + failures != 4
        || router.router().active_count() != 0
        || (!quarantined && !node.is_drained())
    {
        link.poll();
        router.poll();
        node.poll();
        while let Some(ev) = gw.poll() {
            match ev {
                Incoming::StreamOpen(mut rx) => {
                    let head = rx.take_head(&RESPONSE_STREAM).unwrap();
                    assert_eq!(head.status_code, 200);
                    opened.insert(rx.id(), (head.req_id, rx));
                }
                Incoming::StreamItem { stream, item, .. } => {
                    let chunk = item.take(&RESPONSE_STREAM).unwrap();
                    assert!(!chunk.failed);
                    streams
                        .entry(opened[&stream].0)
                        .or_default()
                        .extend(chunk.payload);
                }
                Incoming::StreamEnd { stream, result } => {
                    result.unwrap();
                    assert!(opened.remove(&stream).is_some());
                    ended += 1;
                }
                Incoming::Message(env) => {
                    let failure = env.take(&keel_router::wire::JOB_FAILED).unwrap();
                    assert_eq!(failure.req_id, ReqId(4));
                    assert_eq!(failure.error.code, "handoff_failed");
                    failures += 1;
                }
                _ => {}
            }
        }
        assert!(
            Instant::now() < until,
            "ended {ended}, active {}",
            router.router().active_count()
        );
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(failures, usize::from(fault.is_some() || reject_consumer));
    if quarantined {
        assert!(!node.is_drained());
        assert!(node.reregister().is_err());
    }
    if reject_consumer {
        for id in node.replica_ids() {
            let r = router.router().registration(id).unwrap();
            if r.cache.authority == keel_engine_protocol::CacheAuthority::Leased {
                assert!(router.router().available_permits(id).unwrap() > 0);
            }
        }
    }
    let tokens = |req| {
        let text = std::str::from_utf8(&streams[&ReqId(req)]).unwrap();
        assert_eq!(text.matches("[DONE]").count(), 1);
        text.lines()
            .filter_map(|l| {
                serde_json::from_str::<serde_json::Value>(l.strip_prefix("data: ")?).ok()
            })
            .filter_map(|v| {
                v["choices"][0]["delta"]["content"]
                    .as_str()
                    .map(str::to_owned)
            })
            .collect::<String>()
    };
    assert!(!tokens(2).is_empty());
    assert_eq!(tokens(2), tokens(3));
    if fault.is_none() && !reject_consumer {
        assert_eq!(tokens(2), tokens(4));
    }
    let status = router.router().admin_cluster_status();
    assert!(status.cache_usage.iter().all(|g| g.inflight == 0));
    let current = status
        .nodes
        .iter()
        .find(|n| Some(n.node_id) == node.node_id())
        .unwrap();
    assert_eq!(current.runtime_resources.len(), 5);
    for r in &current.runtime_resources {
        match r {
            ResourceSnapshot::Private(n) | ResourceSnapshot::Leased(n) => {
                assert_eq!(n.reserved, 0);
                assert_eq!(n.step, None);
                if n.tier.is_some()
                    && (fault.is_none() && !reject_consumer
                        || n.tier.as_ref().unwrap().as_str() != "split")
                {
                    assert_eq!(n.last_usage.unwrap().generated_tokens, budget as u64);
                }
            }
            ResourceSnapshot::Managed { step, .. } => assert!(step.is_some()),
        }
    }
}

#[test]
fn target_template_pd_restart_preserves_kv_and_refreshes_router_capabilities() {
    use keel_engine::{DefaultPolicy, MediaComponent, RoleRestartPlan};
    use keel_engine_protocol::{ExecMode, SpawnConfig, VISION_BATCH_V1};
    use keel_node::RoleRestartRebuilder;
    use keel_router::wire::AdminReplicaRoleReq;
    use keel_router::{ClusterState, NodeAssigner, NodeAssignment, NodeState};

    struct AsymmetricTemplateAssigner {
        prefill_json: String,
        decode_json: String,
    }

    impl NodeAssigner for AsymmetricTemplateAssigner {
        fn plan_node_assignment(
            &mut self,
            _node: &NodeState,
            _cluster: &ClusterState,
        ) -> Option<NodeAssignment> {
            None
        }

        fn role_extra_config(&self, _node: &NodeState, role: ReplicaRole) -> Option<String> {
            match role {
                ReplicaRole::Prefill => Some(self.prefill_json.clone()),
                ReplicaRole::Decode => Some(self.decode_json.clone()),
                ReplicaRole::Hybrid => None,
            }
        }
    }

    let prefill_json = serde_json::json!({
        "max_seqs": 16,
        "max_batch_tokens": 256,
        "enable_vision": true,
        "adaptive_spec_widths": [],
        "modes": [ExecMode::Prefill, ExecMode::ChunkedPrefill],
    })
    .to_string();
    let decode_json = serde_json::json!({
        "max_seqs": 32,
        "max_batch_tokens": 512,
        "enable_vision": false,
        "adaptive_spec_widths": [[16, 3], [32, 1]],
        "modes": [ExecMode::Decode, ExecMode::SpecDraft, ExecMode::SpecVerify],
    })
    .to_string();

    let base_mock = MockConfig {
        model_id: "pd-template-restart".into(),
        page_tokens: 4,
        vocab_size: 64,
        max_seqs: 16,
        max_batch_tokens: 256,
        max_queue_depth: 2,
        has_boundary: false,
        has_handoff: true,
        support_spec: true,
        ..MockConfig::default()
    };

    type MockTemplate = (MockConfig, Vec<(usize, u16)>, bool);
    let parse_tpl = |base: &MockConfig, raw: &str| -> Result<MockTemplate, String> {
        let v: serde_json::Value = serde_json::from_str(raw).map_err(|e| e.to_string())?;
        let max_seqs = v["max_seqs"].as_u64().ok_or("missing max_seqs")? as u32;
        let max_batch_tokens = v["max_batch_tokens"]
            .as_u64()
            .ok_or("missing max_batch_tokens")? as u32;
        let enable_vision = v["enable_vision"]
            .as_bool()
            .ok_or("missing enable_vision")?;
        let adaptive: Vec<(usize, u16)> =
            serde_json::from_value(v["adaptive_spec_widths"].clone()).map_err(|e| e.to_string())?;
        let modes: Vec<ExecMode> =
            serde_json::from_value(v["modes"].clone()).map_err(|e| e.to_string())?;
        let cfg = MockConfig {
            max_seqs,
            max_batch_tokens,
            modes: Some(modes),
            disable_vision: !enable_vision,
            ..base.clone()
        };
        Ok((cfg, adaptive, enable_vision))
    };
    let make_spawn = |cfg: &MockConfig| {
        let mut spawn = SpawnConfig::new(keel_engine_mock::mock_binary_path());
        spawn.args = vec!["--config-json".into(), serde_json::to_string(cfg).unwrap()];
        spawn
    };
    let make_rebuilder = |base: MockConfig| -> RoleRestartRebuilder {
        Arc::new(move |_role, _tier, extra_json| {
            let raw = extra_json.ok_or_else(|| "missing role template JSON".to_string())?;
            let (cfg, adaptive, enable_vision) = parse_tpl(&base, raw)?;
            let spawn = make_spawn(&cfg);
            let policy = Box::new(DefaultPolicy {
                prefill_chunk: if enable_vision { 128 } else { 32 },
                lookahead: false,
                adaptive_spec_widths: adaptive,
                ..Default::default()
            });
            let media = enable_vision.then(|| MediaComponent::new(1 << 20));
            Ok(RoleRestartPlan {
                profiles: None,
                spawn,
                policy,
                components: media
                    .into_iter()
                    .map(|c| Box::new(c) as Box<dyn keel_engine::ReplicaComponent>)
                    .collect(),
            })
        })
    };

    let link = Link::new(LinkConfig {
        name: "pd-template-cluster".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let mut router = RouterEndpoint::new(
        Router::new(
            default_policy(),
            RouterConfig {
                reject_when_no_healthy_replicas: true,
                ..RouterConfig::default()
            },
        )
        .with_node_assigner(AsymmetricTemplateAssigner {
            prefill_json: prefill_json.clone(),
            decode_json: decode_json.clone(),
        }),
        link.clone(),
        router_ep,
    );
    let mut gw = link.endpoint("gateway", EndpointOpts::default()).unwrap();
    let pool = make_mt_pool();
    let fabric = Fabric::new(FabricConfig {
        name: "pd-template-fabric".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let layouts = Arc::new(Layouts::default());

    let (p_cfg, _, _) = parse_tpl(&base_mock, &prefill_json).unwrap();
    let (d_cfg, _, _) = parse_tpl(&base_mock, &decode_json).unwrap();
    let domain = CacheDomain::of(&p_cfg.capabilities());
    let local_cache = Arc::new(LocalCache::new(Domain::of(&p_cfg.capabilities())));

    let p_client = EngineClient::spawn_supervised(make_spawn(&p_cfg)).unwrap();
    let p_pid_initial = p_client.child_id().unwrap();
    let mut built_p = build_client_replica(
        p_client,
        &fabric,
        &layouts,
        &local_cache,
        64,
        16,
        ReplicaRole::Prefill,
        None,
        "p0",
    );
    built_p.spec.role_rebuilder = Some(make_rebuilder(base_mock.clone()));

    let d_client = EngineClient::spawn_supervised(make_spawn(&d_cfg)).unwrap();
    let d_pid_initial = d_client.child_id().unwrap();
    let mut built_d = build_client_replica(
        d_client,
        &fabric,
        &layouts,
        &local_cache,
        64,
        16,
        ReplicaRole::Decode,
        Some(TierId::new("fast")),
        "d0",
    );
    built_d.spec.role_rebuilder = Some(make_rebuilder(base_mock.clone()));

    let mut node = NodeMaster::new(
        NodeMasterConfig::new(router_addr, "loopback:pd-template-fabric"),
        link.clone(),
        link.endpoint("node", EndpointOpts::default()).unwrap(),
        fabric,
        layouts,
        &pool,
        pool.lane("stream").unwrap(),
        Arc::new(DummyOutputFactory::new(64)),
        vec![],
        vec![built_p.spec, built_d.spec],
    )
    .unwrap();
    register_nodes(&link, &mut router, &mut [&mut node]);

    let ids = node.replica_ids();
    assert_eq!(ids.len(), 2);
    let rep_p = ids
        .iter()
        .copied()
        .find(|&id| router.router().cluster().replica(id).unwrap().role == ReplicaRole::Prefill)
        .expect("prefill replica");
    let rep_d = ids
        .iter()
        .copied()
        .find(|&id| router.router().cluster().replica(id).unwrap().role == ReplicaRole::Decode)
        .expect("decode replica");
    let pool_p_orig = router
        .router()
        .cluster()
        .replica(rep_p)
        .unwrap()
        .workspace_pool;
    let pool_d_orig = router
        .router()
        .cluster()
        .replica(rep_d)
        .unwrap()
        .workspace_pool;

    // Confirm asymmetric initial capabilities in Router.
    {
        let rp = router.router().cluster().replica(rep_p).unwrap();
        assert_eq!(rp.role, ReplicaRole::Prefill);
        assert_eq!(rp.capabilities.max_seqs, 16);
        assert!(rp.capabilities.has_feature(VISION_BATCH_V1));
        assert!(rp.capabilities.supports_mode(ExecMode::Prefill));
        assert!(!rp.capabilities.supports_mode(ExecMode::Decode));

        let rd = router.router().cluster().replica(rep_d).unwrap();
        assert_eq!(rd.role, ReplicaRole::Decode);
        assert_eq!(rd.capabilities.max_seqs, 32);
        assert!(!rd.capabilities.has_feature(VISION_BATCH_V1));
        assert!(rd.capabilities.supports_mode(ExecMode::Decode));
        assert!(!rd.capabilities.supports_mode(ExecMode::Prefill));
    }

    let run_request = |req_id: u64,
                       prompt: Vec<u32>,
                       router: &mut RouterEndpoint<_>,
                       node: &mut NodeMaster,
                       gw: &mut keel_link::Endpoint|
     -> (String, Vec<keel_router::PageKey>) {
        let job = make_job(
            req_id,
            "pd-template-restart",
            "fast",
            &domain,
            prompt,
            4,
            IngressReturn {
                proc_name: link.name().into(),
                ep_id: gw.id().0,
                link_addr: None,
            },
        );
        let keys = job.page_keys.clone();
        let reply = router.router_mut().submit_job(job);
        assert!(
            reply.accepted,
            "request {req_id} rejected: {:?}",
            reply.reject_error
        );
        let mut opened = HashMap::new();
        let mut out = Vec::new();
        let mut ended = false;
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            link.poll();
            router.poll();
            node.poll();
            while let Some(ev) = gw.poll() {
                match ev {
                    Incoming::StreamOpen(mut rx) => {
                        let head = rx.take_head(&RESPONSE_STREAM).unwrap();
                        assert_eq!(head.status_code, 200);
                        opened.insert(rx.id(), rx);
                    }
                    Incoming::StreamItem { item, .. } => {
                        let chunk = item.take(&RESPONSE_STREAM).unwrap();
                        out.extend(chunk.payload);
                    }
                    Incoming::StreamEnd { stream, result } => {
                        result.unwrap();
                        opened.remove(&stream);
                        ended = true;
                    }
                    Incoming::Message(env) => panic!("unexpected failure {:?}", env.method()),
                    _ => {}
                }
            }
            if ended && router.router().active_count() == 0 {
                return (String::from_utf8_lossy(&out).into_owned(), keys);
            }
            assert!(Instant::now() < deadline, "request {req_id} timed out");
            thread::sleep(Duration::from_millis(1));
        }
    };

    // Step 1: Execute a live request before restart so KV pages populate the cluster workspaces.
    let rep_domain = router
        .router()
        .cluster()
        .replica(rep_p)
        .unwrap()
        .domain
        .clone();
    let shared_prompt: Vec<u32> = (1..=16).collect();
    let (resp1, shared_keys) =
        run_request(1, shared_prompt.clone(), &mut router, &mut node, &mut gw);
    assert!(resp1.contains("[DONE]"));
    assert_eq!(shared_keys.len(), 4);
    let (_, local_p_before) = router.router().cache().prefix_local_contiguous(
        &rep_domain,
        pool_p_orig,
        &shared_keys,
        4,
        &[],
    );
    let (_, local_d_before) = router.router().cache().prefix_local_contiguous(
        &rep_domain,
        pool_d_orig,
        &shared_keys,
        4,
        &[],
    );
    assert!(
        local_p_before > 0 || local_d_before > 0,
        "at least one Master-owned workspace should hold cached prompt pages before restart (p={local_p_before}, d={local_d_before})"
    );

    // Non-restarting role switch must still be rejected because modes are asymmetric.
    assert!(
        router
            .router_mut()
            .request_role_change(AdminReplicaRoleReq {
                restart: false,
                replica_id: rep_p,
                expected_generation: 0,
                role: ReplicaRole::Decode,
                tier: Some(TierId::new("fast")),
            })
            .is_err()
    );

    // Step 2: Swap roles via target-template process restarts (`restart: true`):
    //   rep_p: Prefill (max_seqs=16, vision=true)  -> Decode  (max_seqs=32, vision=false, adaptive=[(16,3),(32,1)])
    //   rep_d: Decode  (max_seqs=32, vision=false) -> Prefill (max_seqs=16, vision=true)
    assert_eq!(
        router
            .router_mut()
            .request_role_change(AdminReplicaRoleReq {
                restart: true,
                replica_id: rep_p,
                expected_generation: 0,
                role: ReplicaRole::Decode,
                tier: Some(TierId::new("fast")),
            }),
        Ok(1)
    );
    assert_eq!(
        router
            .router_mut()
            .request_role_change(AdminReplicaRoleReq {
                restart: true,
                replica_id: rep_d,
                expected_generation: 0,
                role: ReplicaRole::Prefill,
                tier: None,
            }),
        Ok(1)
    );

    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        link.poll();
        router.poll();
        node.poll();
        let rp = router.router().cluster().replica(rep_p).unwrap();
        let rd = router.router().cluster().replica(rep_d).unwrap();
        // The role acknowledgement and the heartbeat reopening admission
        // are distinct messages. Wait for both sides of the serving route.
        if rp.role_generation == 1
            && rd.role_generation == 1
            && !rp.is_draining()
            && !rd.is_draining()
            && rp.healthy
            && rd.healthy
        {
            break;
        }
        assert!(Instant::now() < deadline, "P <-> D role restart timed out");
        thread::sleep(Duration::from_millis(2));
    }

    // Verify new OS PIDs and preserved cached KV pages (`preserve_kv_v1`).
    let p_pid_after = node
        .replica_mut(rep_p)
        .unwrap()
        .engine_client_mut()
        .unwrap()
        .child_id()
        .unwrap();
    let d_pid_after = node
        .replica_mut(rep_d)
        .unwrap()
        .engine_client_mut()
        .unwrap()
        .child_id()
        .unwrap();
    assert_eq!(
        keel_engine::ComponentHost::prefill_chunk_hint(node.replica(rep_p).unwrap()),
        32
    );
    assert_eq!(
        keel_engine::ComponentHost::prefill_chunk_hint(node.replica(rep_d).unwrap()),
        128
    );
    assert_ne!(p_pid_after, p_pid_initial);
    assert_ne!(d_pid_after, d_pid_initial);

    let (_, local_p_after) = router.router().cache().prefix_local_contiguous(
        &rep_domain,
        pool_p_orig,
        &shared_keys,
        4,
        &[],
    );
    let (_, local_d_after) = router.router().cache().prefix_local_contiguous(
        &rep_domain,
        pool_d_orig,
        &shared_keys,
        4,
        &[],
    );
    assert_eq!(
        local_p_after, local_p_before,
        "Master-owned KV prefix pages in pool_p_orig must survive P -> D restart losslessly"
    );
    assert_eq!(
        local_d_after, local_d_before,
        "Master-owned KV prefix pages in pool_d_orig must survive D -> P restart losslessly"
    );

    // Verify Router's ReplicaState.capabilities AND admin_cluster_status atomically updated.
    {
        let rp = router.router().cluster().replica(rep_p).unwrap();
        assert_eq!(rp.role, ReplicaRole::Decode);
        assert_eq!(rp.tier, Some(TierId::new("fast")));
        assert_eq!(rp.workspace_pool, pool_p_orig);
        assert_eq!(rp.capabilities.max_seqs, 32);
        assert_eq!(rp.capabilities.max_batch_tokens, 512);
        assert!(!rp.capabilities.has_feature(VISION_BATCH_V1));
        assert!(rp.capabilities.has_feature("supervised_restart_v1"));
        assert!(rp.capabilities.supports_mode(ExecMode::Decode));
        assert!(!rp.capabilities.supports_mode(ExecMode::Prefill));
        assert_eq!(
            rp.capabilities.extensions["adaptive_spec_widths"],
            serde_json::json!([[16, 3], [32, 1]])
        );

        let rd = router.router().cluster().replica(rep_d).unwrap();
        assert_eq!(rd.role, ReplicaRole::Prefill);
        assert_eq!(rd.tier, None);
        assert_eq!(rd.workspace_pool, pool_d_orig);
        assert_eq!(rd.capabilities.max_seqs, 16);
        assert_eq!(rd.capabilities.max_batch_tokens, 256);
        assert!(rd.capabilities.has_feature(VISION_BATCH_V1));
        assert!(rd.capabilities.has_feature("supervised_restart_v1"));
        assert!(rd.capabilities.supports_mode(ExecMode::Prefill));
        assert!(!rd.capabilities.supports_mode(ExecMode::Decode));
        assert!(
            rd.capabilities
                .extensions
                .get("adaptive_spec_widths")
                .is_none()
        );

        let status = router.router().admin_cluster_status();
        let admin_p = status.nodes[0]
            .replicas
            .iter()
            .find(|r| r.replica_id == rep_p)
            .unwrap();
        let admin_d = status.nodes[0]
            .replicas
            .iter()
            .find(|r| r.replica_id == rep_d)
            .unwrap();
        assert_eq!(admin_p.max_seqs, 32);
        assert_eq!(admin_p.role, ReplicaRole::Decode);
        assert_eq!(admin_d.max_seqs, 16);
        assert_eq!(admin_d.role, ReplicaRole::Prefill);
    }

    // Step 3: Live requests succeed end-to-end on the swapped Prefill (rep_d) -> Decode (rep_p) pair!
    let (resp2, _) = run_request(2, shared_prompt, &mut router, &mut node, &mut gw);
    assert!(resp2.contains("[DONE]"));
    let (resp3, _) = run_request(3, (20..=35).collect(), &mut router, &mut node, &mut gw);
    assert!(resp3.contains("[DONE]"));

    node.shutdown(false);
}

#[test]
fn in_place_decode_tier_switch_completes_inflight_old_tier_and_admits_new_tier_below_limit() {
    use keel_router::resource::{
        AdmissionLimits, ResourceAction, ResourcePlan, ResourcePolicy, ResourceView,
    };
    use keel_router::{ReplicaId, wire::AdminReplicaRoleReq};
    use std::collections::HashSet;

    struct FixedDecodeLimit {
        replica: ReplicaId,
        limit: u32,
    }
    impl ResourcePolicy for FixedDecodeLimit {
        fn plan(&mut self, view: &ResourceView<'_>) -> ResourcePlan {
            let Some(rep) = view.cluster.replica(self.replica) else {
                return ResourcePlan::default();
            };
            if rep.tier.as_ref().is_some_and(|t| t.as_str() == "fast") {
                ResourcePlan {
                    actions: vec![ResourceAction::SetLimits {
                        replica_id: self.replica,
                        expected_generation: rep.role_generation,
                        limits: AdmissionLimits {
                            decode: Some(self.limit),
                            ..Default::default()
                        },
                    }],
                }
            } else {
                ResourcePlan::default()
            }
        }
    }

    let cfg = MockConfig {
        model_id: "m".into(),
        max_seqs: 8,
        page_tokens: 4,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        ..MockConfig::default()
    };
    let link = Link::new(LinkConfig {
        name: "in-place-tier-switch".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let addr = router_ep.addr();
    let mut router = RouterEndpoint::new(
        Router::new(
            default_policy(),
            RouterConfig {
                reject_when_no_healthy_replicas: false,
                ..RouterConfig::default()
            },
        ),
        link.clone(),
        router_ep,
    );
    let mut gw = link.endpoint("gw", EndpointOpts::default()).unwrap();
    let pool = make_mt_pool();
    let layouts = Arc::new(Layouts::default());
    let fabric = Fabric::new(FabricConfig {
        name: "in-place-node".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let cache = Arc::new(LocalCache::new(Domain::of(&cfg.capabilities())));

    let p_built = build_mock_replica(
        cfg.clone(),
        &fabric,
        &layouts,
        &cache,
        128,
        8,
        ReplicaRole::Prefill,
        None,
        "p0",
    );
    // Hold the first Decode step across the role ACK so the old requests
    // overlap even if the mock can finish a stream before the next Prefill.
    let paused = Arc::new(AtomicBool::new(true));
    let held = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let d_built = build_gated_replica(
        cfg,
        GatedSlaveControl {
            pause_after_steps: 0,
            paused: paused.clone(),
            held_steps: held.clone(),
        },
        &fabric,
        &layouts,
        &cache,
        128,
        8,
        ReplicaRole::Decode,
        Some(TierId::new("standard")),
        "d0",
    );
    let domain = d_built.domain.clone();
    let mut node = NodeMaster::new(
        NodeMasterConfig::new(addr, "loopback:in-place-node"),
        link.clone(),
        link.endpoint("node", EndpointOpts::default()).unwrap(),
        fabric,
        layouts,
        &pool,
        pool.lane("stream").unwrap(),
        Arc::new(DummyOutputFactory::new(64)),
        vec![],
        vec![p_built.spec, d_built.spec],
    )
    .unwrap();
    register_nodes(&link, &mut router, &mut [&mut node]);
    let rep_d = router
        .router()
        .cluster()
        .all_replicas()
        .find(|rep| rep.role == ReplicaRole::Decode && rep.ep_name == "d0")
        .expect("registered standard decoder")
        .id;
    router.router_mut().set_resource_policy(FixedDecodeLimit {
        replica: rep_d,
        limit: 2,
    });

    let submit = |router: &mut RouterEndpoint<_>, req: u64, tier: &str, max_new_tokens: u32| {
        let job = make_job(
            req,
            "m",
            tier,
            &domain,
            (1..=10).collect(),
            max_new_tokens,
            IngressReturn {
                proc_name: link.name().into(),
                ep_id: gw.id().0,
                link_addr: None,
            },
        );
        assert!(router.router_mut().submit_job(job).accepted);
    };

    // Start 3 long-running standard requests (max_new_tokens: 12, 30, 60) on d0 (active=3 > fast limit=2).
    submit(&mut router, 1, "standard", 12);
    submit(&mut router, 2, "standard", 30);
    submit(&mut router, 3, "standard", 60);

    let timeout = Instant::now() + Duration::from_secs(15);
    while router.router().resources()[&rep_d].active_decodes < 3
        || held.load(Ordering::Acquire) == 0
    {
        link.poll();
        router.poll();
        node.poll();
        assert!(
            Instant::now() < timeout,
            "waiting for 3 active standard decodes"
        );
    }

    // Trigger in-place Decode -> Decode tier switch (standard -> fast, restart=false) WHILE active=3!
    assert_eq!(
        router
            .router_mut()
            .request_role_change(AdminReplicaRoleReq {
                restart: false,
                replica_id: rep_d,
                expected_generation: 0,
                role: ReplicaRole::Decode,
                tier: Some(TierId::new("fast")),
            }),
        Ok(1)
    );

    // Wait for NodeMaster to ACK REPLICA_ROLE_APPLIED while standard requests are STILL running!
    while router
        .router()
        .cluster()
        .replica(rep_d)
        .unwrap()
        .role_generation
        < 1
    {
        link.poll();
        router.poll();
        node.poll();
        assert!(
            Instant::now() < timeout,
            "waiting for in-place role switch ack"
        );
    }
    let draining_at_switch =
        router.router().resources()[&rep_d].draining_other_tier_decodes(Some(&TierId::new("fast")));
    paused.store(false, Ordering::Release);
    assert_eq!(
        draining_at_switch, 3,
        "old leases must survive the tier ACK"
    );

    // Submit 2 fast requests while old standard requests are finishing.
    submit(&mut router, 10, "fast", 5);
    submit(&mut router, 11, "fast", 5);

    let mut opened = HashMap::new();
    let mut outputs = HashMap::<ReqId, Vec<u8>>::new();
    let mut ended = HashSet::new();
    let mut fast_admitted_while_std_active = false;
    // StreamEnd and FINISH_LEASE travel on independent endpoints. Wait for
    // both before reading the router's per-tier generation accounting.
    while ended.len() < 5 || router.router().active_count() != 0 {
        link.poll();
        router.poll();
        node.poll();
        let res = &router.router().resources()[&rep_d];
        let fast_active = res
            .active_decodes_by_tier
            .get(&TierId::new("fast"))
            .copied()
            .unwrap_or(0);
        let std_active = res
            .active_decodes_by_tier
            .get(&TierId::new("standard"))
            .copied()
            .unwrap_or(0);
        if fast_active > 0 && std_active > 0 {
            fast_admitted_while_std_active = true;
            assert!(
                res.active_decodes <= 2,
                "fast must never exceed its batch limit (2) while taking over (active={})",
                res.active_decodes
            );
        }
        while let Some(ev) = gw.poll() {
            match ev {
                Incoming::StreamOpen(mut rx) => {
                    let head = rx.take_head(&RESPONSE_STREAM).unwrap();
                    assert_eq!(head.status_code, 200);
                    opened.insert(rx.id(), (head.req_id, rx));
                }
                Incoming::StreamItem { stream, item, .. } => {
                    let chunk = item.take(&RESPONSE_STREAM).unwrap();
                    outputs
                        .entry(opened[&stream].0)
                        .or_default()
                        .extend(chunk.payload);
                }
                Incoming::StreamEnd { stream, result } => {
                    result.unwrap();
                    let (req_id, _) = opened.remove(&stream).unwrap();
                    ended.insert(req_id);
                }
                Incoming::Message(env) => panic!("unexpected failure {:?}", env.method()),
                _ => {}
            }
        }
        assert!(Instant::now() < timeout, "ended={ended:?}");
    }

    assert!(
        fast_admitted_while_std_active,
        "fast should smoothly start admitting once active_decodes < 2 while standard is still finishing"
    );
    for id in [1, 2, 3, 10, 11] {
        let text = std::str::from_utf8(&outputs[&ReqId(id)]).unwrap();
        assert!(
            text.contains("[DONE]"),
            "request {id} did not finish cleanly"
        );
    }
    let status = router.router().admin_cluster_status();
    let std_load = status
        .group_load
        .iter()
        .find(|g| g.tier.as_str() == "standard")
        .unwrap();
    let fast_load = status
        .group_load
        .iter()
        .find(|g| g.tier.as_str() == "fast")
        .unwrap();
    assert_eq!(std_load.completed_generations, 3);
    assert_eq!(std_load.generated_tokens, 12 + 30 + 60);
    assert_eq!(fast_load.completed_generations, 2);
    assert_eq!(fast_load.generated_tokens, 5 + 5);
    let rep_admin = status.nodes[0]
        .replicas
        .iter()
        .find(|r| r.replica_id == rep_d)
        .unwrap();
    assert_eq!(rep_admin.home_tier, Some(TierId::new("standard")));
    assert_eq!(rep_admin.tier, Some(TierId::new("fast")));
    assert!(rep_admin.preempted);
    assert_eq!(rep_admin.draining_other_tier_seqs, 0);

    node.shutdown(false);
}

#[test]
fn native_retirement_with_unreachable_gateway_releases_the_outbound_stream() {
    use keel_engine::{EngineSession, RequestReplica, RestartMode};
    use keel_engine_protocol::SchedulerOwner;
    let link = Link::new(LinkConfig {
        name: "native-gateway-gone".into(),
        ..Default::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", Default::default()).unwrap();
    let addr = router_ep.addr();
    let mut router = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );
    let pool = make_mt_pool();
    let fabric = Fabric::new(FabricConfig::default()).unwrap();
    let layouts = Arc::new(Layouts::default());
    let mut node = NodeMaster::new(
        NodeMasterConfig::new(addr, "loopback:native-gateway-gone"),
        link.clone(),
        link.endpoint("node", Default::default()).unwrap(),
        fabric.clone(),
        layouts.clone(),
        &pool,
        pool.lane("stream").unwrap(),
        Arc::new(DummyOutputFactory::new(64)),
        vec![],
        vec![],
    )
    .unwrap();
    let cfg = MockConfig {
        model_id: "private".into(),
        page_tokens: 4,
        vocab_size: 64,
        request_mode: true,
        ..Default::default()
    };
    let domain = Domain::of(&cfg.capabilities());
    let wire = cfg.spawn(keel_engine_mock::mock_binary_path()).unwrap();
    let plan =
        keel_engine::select_plan(wire.offer(), SchedulerOwner::Request, RestartMode::Disabled)
            .unwrap();
    let session =
        EngineSession::bind(wire, plan, &fabric, &layouts, None, &KvPoolSpec::default()).unwrap();
    node.add_request_runtime(
        "native".into(),
        ReplicaRole::Hybrid,
        Some(TierId::new("fast")),
        Box::new(RequestReplica::new(session).unwrap()),
    )
    .unwrap();
    register_nodes(&link, &mut router, &mut [&mut node]);
    let id = node.replica_ids()[0];
    let gw = link.endpoint("gone", Default::default()).unwrap();
    let ingress = IngressReturn {
        proc_name: link.name().into(),
        ep_id: gw.id().0,
        link_addr: None,
    };
    drop(gw);
    let job = make_job(700, "private", "fast", &domain, vec![1, 2], 1, ingress);
    assert!(router.router_mut().submit_job(job).accepted);
    let deadline = Instant::now() + Duration::from_secs(8);
    // A recent engine pressure sample can still count a retired request
    // until the next report arrives or the sample expires.
    while !node.is_drained()
        || router.router().active_count() != 0
        || router.router().available_permits(id) != Some(cfg.max_seqs)
    {
        link.poll();
        router.poll();
        node.poll();
        assert!(
            Instant::now() < deadline,
            "native outbound stream or capacity did not recover"
        );
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(router.router().available_permits(id), Some(cfg.max_seqs));
}

#[path = "node_e2e/elastic.rs"]
mod elastic;

#[path = "node_e2e/recall.rs"]
mod recall;
