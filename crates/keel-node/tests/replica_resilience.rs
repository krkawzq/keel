use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use keel_engine::planning::EngineClient;
use keel_engine::{
    DefaultPolicy, Domain, HostPool, KvBacking, KvPool, KvPoolSpec, Layouts, LocalCache,
    RecoveryPolicy, Replica, ReplicaConfig,
};
use keel_engine_mock::{MockConfig, MockScenario, mock_binary_path, run_slave_conn};
use keel_engine_protocol::{
    ClientConfig, ExecMode, KindId, SamplingParams, SlaveConn, SpawnConfig,
};
use keel_link::{EndpointOpts, Incoming, Link, LinkConfig};
use keel_multithread::{LaneConfig, Pool, PoolConfig};
use keel_node::{
    HostPoolAttachment, ManagedReplicaSpec, NodeMaster, NodeMasterConfig, ReplicaColdRebuilder,
    StreamOutputFactory,
};
use keel_protocol::{Envelope, Surface};
use keel_render::{FinishReason, OutputError, OutputEvent, OutputParser, Usage};
use keel_router::policy::defaults::{DefaultRouterPolicy, default_policy};
use keel_router::wire::{AdminReplicaRecoverReq, RESPONSE_STREAM, ReplicaHealthState};
use keel_router::{
    CacheDomain, CacheTier, IngressReturn, PageKey, PreprocessedJob, ReplicaRole, ReqId, Router,
    RouterConfig, RouterEndpoint, StorageScope, TierId,
};
use keel_stream::StreamInit;
use keel_tokenize::{Detokenizer, TokenRole, Tokenizer};
use keel_transport::{Fabric, FabricConfig};
use serde_json::json;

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
struct DummyParser {
    completion_tokens: usize,
}

impl OutputParser for DummyParser {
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
    fn new() -> Self {
        Self {
            detokenizer: synthetic_detokenizer(128),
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
            parser: Box::new(DummyParser::default()),
            detokenizer: self.detokenizer.clone(),
            stop: stop_strings,
        })
    }
}

fn make_mt_pool() -> Pool {
    Pool::new(PoolConfig {
        threads: 1,
        lanes: vec![LaneConfig::new("stream")],
        ..Default::default()
    })
    .unwrap()
}

fn mock_cfg(model_id: &str) -> MockConfig {
    MockConfig {
        model_id: model_id.into(),
        page_tokens: 4,
        vocab_size: 128,
        max_seqs: 8,
        max_batch_tokens: 256,
        max_queue_depth: 2,
        has_boundary: false,
        has_handoff: true,
        support_spec: false,
        modes: Some(vec![
            ExecMode::Prefill,
            ExecMode::ChunkedPrefill,
            ExecMode::Decode,
        ]),
        disable_vision: true,
        ..Default::default()
    }
}

fn build_supervised_replica(
    cfg: &MockConfig,
    fabric: &Arc<Fabric>,
    layouts: &Arc<Layouts>,
    cache: Option<Arc<LocalCache>>,
) -> Result<(Replica, Vec<u32>), String> {
    let mut spawn = SpawnConfig::new(mock_binary_path());
    spawn.args = vec!["--config-json".into(), serde_json::to_string(cfg).unwrap()];
    let mut client = EngineClient::spawn_supervised(spawn).map_err(|e| e.to_string())?;
    let cache =
        cache.unwrap_or_else(|| Arc::new(LocalCache::new(Domain::of(client.capabilities()))));
    let kv_spec = KvPoolSpec {
        every_page_slots: 32,
        boundary_slots: 0,
        handoff_slots: 8,
        align: 64,
        backing: KvBacking::default(),
        ..Default::default()
    };
    let kv_pool = KvPool::alloc_and_attach(fabric, cache.as_ref(), layouts, &mut client, &kv_spec)
        .map_err(|e| e.to_string())?;
    let slots = vec![32, 8];
    let replica = Replica::open(
        client,
        kv_pool,
        cache,
        fabric.clone(),
        layouts.clone(),
        Box::new(DefaultPolicy::default()),
        ReplicaConfig {
            decode_pages: 4,
            grant_pages: 4,
            grow_watermark: 1,
            next_pool: None,
        },
    )
    .map_err(|e| e.to_string())?;
    Ok((replica, slots))
}

fn build_inproc_replica(
    cfg: &MockConfig,
    fabric: &Arc<Fabric>,
    layouts: &Arc<Layouts>,
    cache: Option<Arc<LocalCache>>,
) -> Result<(Replica, Vec<u32>), String> {
    let (master, slave) = std::os::unix::net::UnixStream::pair().map_err(|e| e.to_string())?;
    let slave = SlaveConn::from_stream(slave).map_err(|e| e.to_string())?;
    let cfg_clone = cfg.clone();
    thread::spawn(move || {
        let _ = run_slave_conn(cfg_clone, slave);
    });
    let wire = keel_engine_protocol::EngineClient::from_stream(master, ClientConfig::default())
        .map_err(|e| e.to_string())?;
    let mut client = EngineClient::step(wire).map_err(|e| e.to_string())?;
    let cache =
        cache.unwrap_or_else(|| Arc::new(LocalCache::new(Domain::of(client.capabilities()))));
    let kv_spec = KvPoolSpec {
        every_page_slots: 32,
        boundary_slots: 0,
        handoff_slots: 8,
        align: 64,
        backing: KvBacking::default(),
        ..Default::default()
    };
    let kv_pool = KvPool::alloc_and_attach(fabric, cache.as_ref(), layouts, &mut client, &kv_spec)
        .map_err(|e| e.to_string())?;
    let replica = Replica::open(
        client,
        kv_pool,
        cache,
        fabric.clone(),
        layouts.clone(),
        Box::new(DefaultPolicy::default()),
        ReplicaConfig {
            decode_pages: 4,
            grant_pages: 4,
            grow_watermark: 1,
            next_pool: None,
        },
    )
    .map_err(|e| e.to_string())?;
    Ok((replica, vec![32, 8]))
}

fn make_job(
    req_id: u64,
    model_id: &str,
    domain: &CacheDomain,
    gw_ep_id: u64,
    proc_name: &str,
) -> PreprocessedJob {
    let tokens: Vec<u32> = (0..12).map(|i| 20 + i + (req_id as u32 % 17)).collect();
    let keys: Vec<PageKey> = (1..=3u128)
        .map(|i| PageKey(req_id as u128 * 100 + i))
        .collect();
    PreprocessedJob {
        trace_id: 0,
        tokenizer_id: None,
        req_id: ReqId(req_id),
        model_id: model_id.into(),
        tier: TierId::new("default"),
        cache_domain: Some(domain.clone()),
        priority: 0,
        tenant: b"tenant-1".to_vec(),
        billing: Default::default(),
        usage_keys: Vec::new(),
        usage_seed: None,
        shared_page_keys: false,
        tokens,
        page_keys: keys,
        media_spans: vec![],
        media_blobs: vec![],
        sampling: SamplingParams::default(),
        max_new_tokens: 4,
        stop_strings: vec![],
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
        output_init: vec![],
        policy_meta: vec![],
        ingress: IngressReturn {
            proc_name: proc_name.into(),
            ep_id: gw_ep_id,
            link_addr: None,
        },
    }
}

fn drive_request_to_completion(
    link: &Link,
    router: &mut RouterEndpoint<DefaultRouterPolicy>,
    nodes: &mut [&mut NodeMaster],
    gw: &mut keel_link::Endpoint,
    job: PreprocessedJob,
    timeout: Duration,
) {
    assert!(router.router_mut().submit_job(job).accepted);
    let deadline = Instant::now() + timeout;
    let mut saw_stream = false;
    let mut open_rx = None;
    let mut done = false;
    while !done {
        link.poll();
        router.poll();
        for n in nodes.iter_mut() {
            n.poll();
        }
        while let Some(ev) = gw.poll() {
            match ev {
                Incoming::StreamOpen(mut rx) => {
                    if let Ok(_head) = rx.take_head(&RESPONSE_STREAM) {
                        saw_stream = true;
                        open_rx = Some(rx);
                    }
                }
                Incoming::StreamItem { item, .. } => {
                    if let Ok(chunk) = item.take(&RESPONSE_STREAM)
                        && chunk.is_final
                    {
                        done = true;
                    }
                }
                Incoming::StreamEnd { result, .. } => {
                    assert!(result.is_ok(), "stream ended with error: {result:?}");
                    done = true;
                }
                Incoming::Message(env) if env.method() == keel_router::wire::JOB_FAILED.id() => {
                    let failed = env.take(&keel_router::wire::JOB_FAILED).unwrap();
                    panic!("request failed unexpectedly: {:?}", failed.error);
                }
                _ => {}
            }
        }
        assert!(
            Instant::now() < deadline,
            "request timed out (saw_stream={saw_stream})"
        );
        thread::sleep(Duration::from_millis(2));
    }
    assert!(saw_stream);
    drop(open_rx);
}

#[test]
fn tier1_hot_reattach_bumps_epoch_and_completes_explicit_master_handshake() {
    let link = Link::new(LinkConfig {
        name: "resilience-tier1".into(),
        ..Default::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let mut router = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );
    let mut gw = link.endpoint("gw", EndpointOpts::default()).unwrap();
    let pool = make_mt_pool();

    let cfg = mock_cfg("tier1-model");
    let domain = CacheDomain::from_capabilities(&cfg.capabilities());
    let fabric = Fabric::new(FabricConfig {
        name: "tier1-node".into(),
        ..Default::default()
    })
    .unwrap();
    let layouts = Arc::new(Layouts::default());
    let (mut replica, slots) = build_supervised_replica(&cfg, &fabric, &layouts, None).unwrap();
    let initial_pid = replica.engine_client_mut_for_test_pid();

    let mut node_cfg = NodeMasterConfig::new(router_addr, "loopback:tier1-node");
    // Only the explicit post-reattach Online report can restore placement.
    node_cfg.heartbeat_interval = Duration::ZERO;
    let mut node = NodeMaster::new(
        node_cfg,
        link.clone(),
        link.endpoint("node", EndpointOpts::default()).unwrap(),
        fabric,
        layouts,
        &pool,
        pool.lane("stream").unwrap(),
        Arc::new(DummyOutputFactory::new()),
        vec![],
        vec![ManagedReplicaSpec {
            replica,
            role: ReplicaRole::Hybrid,
            tier: Some(TierId::new("default")),
            ep_name: "h0".into(),
            slots_per_kind: slots,
            role_rebuilder: None,
            cold_rebuilder: None,
        }],
    )
    .unwrap();

    node.start_register().unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while !node.is_registered() {
        link.poll();
        router.poll();
        node.poll();
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(2));
    }

    let rid = node.replica_ids()[0];
    let orig_regions = router
        .router()
        .cluster()
        .replica(rid)
        .unwrap()
        .workspace_regions
        .clone();
    assert_eq!(
        router
            .router()
            .cluster()
            .replica(rid)
            .unwrap()
            .replica_epoch,
        0
    );

    let gw_id = gw.id().0;
    // Serve request #1 before crash.
    drive_request_to_completion(
        &link,
        &mut router,
        &mut [&mut node],
        &mut gw,
        make_job(1, "tier1-model", &domain, gw_id, "resilience-tier1"),
        Duration::from_secs(10),
    );

    // Inject engine crash -> Tier 1 Hot Reattach (preserve_kv_v1) -> REPLICA_REATTACHED -> epoch=1!
    let client = node.replica_mut(rid).unwrap().engine_client_mut().unwrap();
    let old_pid = client.child_id();
    assert_eq!(old_pid, initial_pid);
    MockScenario {
        crash_after: Some(0),
        ..Default::default()
    }
    .apply(client)
    .unwrap();
    // Submit a request to trigger the injected step disconnect.
    let _ = router.router_mut().submit_job(make_job(
        2,
        "tier1-model",
        &domain,
        gw_id,
        "resilience-tier1",
    ));

    let recover_deadline = Instant::now() + Duration::from_secs(15);
    loop {
        link.poll();
        router.poll();
        node.poll();
        while gw.poll().is_some() {}
        let rep = router.router().cluster().replica(rid).unwrap();
        let cur_pid = node
            .replica_mut(rid)
            .unwrap()
            .engine_client_mut()
            .and_then(|c| c.child_id());
        if rep.healthy && rep.replica_epoch == 1 && cur_pid.is_some() && cur_pid != old_pid {
            assert_eq!(rep.health_state, ReplicaHealthState::Online { epoch: 1 });
            assert_eq!(
                rep.workspace_regions, orig_regions,
                "Tier 1 hot reattach must preserve the exact Master-owned GPU regions"
            );
            break;
        }
        assert!(
            Instant::now() < recover_deadline,
            "Tier 1 hot reattach timed out"
        );
        thread::sleep(Duration::from_millis(5));
    }

    // Serve request #3 cleanly after Tier 1 recovery!
    drive_request_to_completion(
        &link,
        &mut router,
        &mut [&mut node],
        &mut gw,
        make_job(3, "tier1-model", &domain, gw_id, "resilience-tier1"),
        Duration::from_secs(10),
    );

    node.shutdown(false);
}

#[test]
fn tier2_cold_rebuild_on_quarantined_gpu_preserves_sibling_and_host_kv_and_resumes_pd_handoff() {
    let link = Link::new(LinkConfig {
        name: "resilience-tier2".into(),
        ..Default::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let mut router = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );
    let mut gw = link.endpoint("gw", EndpointOpts::default()).unwrap();
    let pool = make_mt_pool();

    let cfg = mock_cfg("tier2-model");
    let caps = cfg.capabilities();
    let domain = CacheDomain::from_capabilities(&caps);

    // Node P hosts TWO Prefill replicas (p0, p1) + a HostLocal KV pool!
    let fabric_p = Fabric::new(FabricConfig {
        name: "tier2-node-p".into(),
        ..Default::default()
    })
    .unwrap();
    let layouts_p = Arc::new(Layouts::default());
    let cache_p = Arc::new(LocalCache::new(Domain::of(&caps)));

    let host_pool = HostPool::alloc(
        &fabric_p,
        cache_p.as_ref(),
        &layouts_p,
        &caps,
        64,
        keel_transport::HostOpts::default(),
        64,
    )
    .unwrap();
    let host_attachment = HostPoolAttachment {
        pool: host_pool,
        tier: CacheTier::HostLocal,
        domain: domain.clone(),
        slots_per_kind: vec![(KindId(0), 64)],
        handoff_staging_slots: 0,
        scope: StorageScope::Local,
    };

    let (rep_p0, slots_p0) =
        build_supervised_replica(&cfg, &fabric_p, &layouts_p, Some(cache_p.clone())).unwrap();
    let (rep_p1, slots_p1) =
        build_supervised_replica(&cfg, &fabric_p, &layouts_p, Some(cache_p.clone())).unwrap();

    let rebuild_calls = Arc::new(AtomicUsize::new(0));
    let retired = Arc::new(std::sync::OnceLock::<keel_transport::RegionDesc>::new());
    let retires_before_bind = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let cold_rebuilder_p0: ReplicaColdRebuilder = {
        let retired = retired.clone();
        let retires_before_bind = retires_before_bind.clone();
        let cfg = cfg.clone();
        let fabric_p = fabric_p.clone();
        let layouts_p = layouts_p.clone();
        let rebuild_calls = rebuild_calls.clone();
        Arc::new(move |_role, _tier, _extra| {
            rebuild_calls.fetch_add(1, Ordering::SeqCst);
            if let Some(desc) = retired.get() {
                let peer = fabric_p
                    .connect(&"loopback:tier2-node-p".parse().unwrap())
                    .unwrap();
                retires_before_bind.store(
                    matches!(
                        fabric_p.import(&peer, desc),
                        Err(keel_transport::Error::RegistrationInvalid(_))
                    ),
                    Ordering::SeqCst,
                );
            }
            build_supervised_replica(&cfg, &fabric_p, &layouts_p, None)
        })
    };

    let mut cfg_p = NodeMasterConfig::new(router_addr, "loopback:tier2-node-p");
    cfg_p.control_ep = "node-p".into();
    cfg_p.heartbeat_interval = Duration::from_millis(50);
    let mut node_p = NodeMaster::new(
        cfg_p,
        link.clone(),
        link.endpoint("node-p", EndpointOpts::default()).unwrap(),
        fabric_p.clone(),
        layouts_p,
        &pool,
        pool.lane("stream").unwrap(),
        Arc::new(DummyOutputFactory::new()),
        vec![host_attachment],
        vec![
            ManagedReplicaSpec {
                replica: rep_p0,
                role: ReplicaRole::Prefill,
                tier: None,
                ep_name: "p0".into(),
                slots_per_kind: slots_p0,
                role_rebuilder: None,
                cold_rebuilder: Some(cold_rebuilder_p0),
            },
            ManagedReplicaSpec {
                replica: rep_p1,
                role: ReplicaRole::Prefill,
                tier: None,
                ep_name: "p1".into(),
                slots_per_kind: slots_p1,
                role_rebuilder: None,
                cold_rebuilder: None,
            },
        ],
    )
    .unwrap();

    // Node D hosts a remote Decode replica (to verify cross-node RDMA/loopback transfer with
    // freshly registered GPU regions after Tier-2 cold rebuild!).
    let fabric_d = Fabric::new(FabricConfig {
        name: "tier2-node-d".into(),
        ..Default::default()
    })
    .unwrap();
    let layouts_d = Arc::new(Layouts::default());
    let (rep_d0, slots_d0) = build_inproc_replica(&cfg, &fabric_d, &layouts_d, None).unwrap();
    let mut cfg_d = NodeMasterConfig::new(router_addr, "loopback:tier2-node-d");
    cfg_d.control_ep = "node-d".into();
    cfg_d.heartbeat_interval = Duration::from_millis(50);
    let mut node_d = NodeMaster::new(
        cfg_d,
        link.clone(),
        link.endpoint("node-d", EndpointOpts::default()).unwrap(),
        fabric_d,
        layouts_d,
        &pool,
        pool.lane("stream").unwrap(),
        Arc::new(DummyOutputFactory::new()),
        vec![],
        vec![ManagedReplicaSpec {
            replica: rep_d0,
            role: ReplicaRole::Decode,
            tier: Some(TierId::new("default")),
            ep_name: "d0".into(),
            slots_per_kind: slots_d0,
            role_rebuilder: None,
            cold_rebuilder: None,
        }],
    )
    .unwrap();

    node_p.start_register().unwrap();
    node_d.start_register().unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while !node_p.is_registered() || !node_d.is_registered() {
        link.poll();
        router.poll();
        node_p.poll();
        node_d.poll();
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(2));
    }

    let mut p_ids = node_p.replica_ids();
    p_ids.sort_by_key(|r| r.0);
    let p0_id = p_ids[0];
    let p1_id = p_ids[1];
    let p_node_id = node_p.node_id().unwrap();
    let orig_p0_regions = router
        .router()
        .cluster()
        .replica(p0_id)
        .unwrap()
        .workspace_regions
        .clone();
    let orig_p1_regions = router
        .router()
        .cluster()
        .replica(p1_id)
        .unwrap()
        .workspace_regions
        .clone();
    let orig_host_regions: Vec<_> = router
        .router()
        .cluster()
        .host_pools()
        .filter(|hp| hp.node_id == p_node_id)
        .flat_map(|hp| hp.regions.iter().map(|&(_, r)| r))
        .collect();
    assert!(!orig_host_regions.is_empty());

    let config = router.router().cluster().node(p_node_id).unwrap();
    let stamp = keel_router::wire::TuningStamp {
        node_id: p_node_id,
        incarnation: config.incarnation,
        assignment_generation: config.assignment_generation,
        replica: p0_id,
        revision: 1,
    };
    let tune = |revision, load_timeout_ms| keel_router::wire::TuneNode {
        stamp: keel_router::wire::TuningStamp { revision, ..stamp },
        settings: keel_router::wire::NodeTuning {
            load_timeout_ms,
            ..Default::default()
        },
        assembly: None,
        prefill_share_barrier: None,
        preprocess: vec![],
    };
    let base = node_p.replica_mut(p0_id).unwrap().runtime_defaults().load;
    let override_ms = 12345;
    let apply = |router: &RouterEndpoint<DefaultRouterPolicy>, node: &mut NodeMaster, msg| {
        router
            .endpoint()
            .send_notify(
                node.endpoint().addr(),
                &keel_router::wire::TUNE_NODE,
                msg,
                keel_link::SendOpts::default(),
            )
            .unwrap();
        link.poll();
        node.poll();
    };
    apply(&router, &mut node_p, tune(1, Some(override_ms)));
    assert_eq!(
        node_p.replica_mut(p0_id).unwrap().runtime_defaults().load,
        Duration::from_millis(12345)
    );

    // Quarantine ONLY p0's GPU workspace regions (simulating GPU DMA/context corruption where
    // `!safe_to_rebind` forces Tier-1 -> Tier-2 Cold Rebuild fallback!).
    node_p
        .replica(p0_id)
        .unwrap()
        .kv_pool()
        .quarantine_regions();

    // Poll until p0 completes Tier-2 Cold Rebuild + REPLICA_REATTACHED (epoch=1) with brand-new global regions!
    let recover_deadline = Instant::now() + Duration::from_secs(15);
    loop {
        link.poll();
        router.poll();
        node_p.poll();
        node_d.poll();
        // Sibling p1 and node_p itself must NEVER be fenced or unhealthy!
        assert!(
            !node_p.kv_access_lost(),
            "single replica quarantine must NOT fence the whole node"
        );
        assert!(
            router.router().cluster().replica(p1_id).unwrap().healthy,
            "sibling replica p1 must remain healthy throughout p0 cold rebuild"
        );
        let p0_state = router.router().cluster().replica(p0_id).unwrap();
        if p0_state.healthy && p0_state.replica_epoch == 1 {
            assert_eq!(
                p0_state.health_state,
                ReplicaHealthState::Online { epoch: 1 }
            );
            assert_eq!(p0_state.workspace_regions.len(), orig_p0_regions.len());
            for &new_r in &p0_state.workspace_regions {
                assert!(
                    !orig_p0_regions.contains(&new_r),
                    "cold rebuild must allocate brand-new global RegionIds"
                );
            }
            for &old_r in &orig_p0_regions {
                assert!(
                    router.router().cluster().region(old_r).is_none(),
                    "retired GPU region must be evicted from Router cluster state"
                );
            }
            break;
        }
        assert!(
            Instant::now() < recover_deadline,
            "Tier 2 cold rebuild timed out"
        );
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(rebuild_calls.load(Ordering::SeqCst), 1);

    // A duplicate revision only acknowledges receipt. Its limits must already
    // be installed on the replacement, and clearing must restore launch values.
    apply(&router, &mut node_p, tune(1, Some(override_ms)));
    assert_eq!(
        node_p.replica_mut(p0_id).unwrap().runtime_defaults().load,
        Duration::from_millis(12345)
    );
    apply(&router, &mut node_p, tune(2, None));
    assert_eq!(
        node_p.replica_mut(p0_id).unwrap().runtime_defaults().load,
        base
    );

    // A forced rebuild retires a healthy export before sampling the new engine's budget.
    let first = router
        .router()
        .cluster()
        .replica(p0_id)
        .unwrap()
        .workspace_regions[0];
    let (desc, pin) = {
        let ranks = node_p
            .layouts()
            .ranks(keel_engine::RegionId(first.0))
            .unwrap();
        let keel_transport::RegionRef::Local(region) = &ranks[0].region else {
            unreachable!()
        };
        (
            fabric_p.export(region).unwrap(),
            region.slice(0, 1).unwrap(),
        )
    };
    let peer = fabric_p
        .connect(&"loopback:tier2-node-p".parse().unwrap())
        .unwrap();
    assert!(fabric_p.import(&peer, &desc).is_ok());
    retired.set(desc).unwrap();

    // A transfer holding a slice keeps its parent registered even after the
    // replica's own client and rank bindings have gone away.
    let op = router
        .router_mut()
        .handle_admin_replica_recover(AdminReplicaRecoverReq {
            replica_id: p0_id,
            force_cold: true,
        });
    assert!(op.ok, "{}", op.message);
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        link.poll();
        router.poll();
        node_p.poll();
        node_d.poll();
        let state = router.router().cluster().replica(p0_id).unwrap();
        if let ReplicaHealthState::Quarantined { reason, .. } = &state.health_state {
            assert!(reason.contains("registration still referenced"), "{reason}");
            break;
        }
        assert!(
            Instant::now() < deadline,
            "pinned retirement was not quarantined"
        );
        thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(rebuild_calls.load(Ordering::SeqCst), 1);
    assert!(!node_p.is_drained());
    assert!(router.router().cluster().region(first).is_some());
    drop(pin);
    while router.router().cluster().region(first).is_some() {
        link.poll();
        router.poll();
        node_p.poll();
        node_d.poll();
        assert!(
            Instant::now() < deadline,
            "released workspace remained in router"
        );
        thread::sleep(Duration::from_millis(2));
    }
    let op = router
        .router_mut()
        .handle_admin_replica_recover(AdminReplicaRecoverReq {
            replica_id: p0_id,
            force_cold: true,
        });
    assert!(op.ok, "{}", op.message);
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        link.poll();
        router.poll();
        node_p.poll();
        node_d.poll();
        let state = router.router().cluster().replica(p0_id).unwrap();
        if state.healthy && state.replica_epoch == 2 {
            break;
        }
        assert!(Instant::now() < deadline, "second cold rebuild timed out");
        thread::sleep(Duration::from_millis(5));
    }
    assert!(
        retires_before_bind.load(Ordering::SeqCst),
        "old workspace remained exported during bind"
    );
    for r in orig_host_regions.iter().chain(&orig_p1_regions) {
        assert!(
            node_p.layouts().ranks(keel_engine::RegionId(r.0)).is_some(),
            "rebuilding a replica must preserve host and sibling layouts"
        );
    }

    assert_eq!(
        router
            .router()
            .cluster()
            .replica(p1_id)
            .unwrap()
            .workspace_regions,
        orig_p1_regions
    );
    for &hr in &orig_host_regions {
        assert!(
            router.router().cluster().region(hr).is_some(),
            "Host KV region {hr:?} must be preserved across replica cold rebuild"
        );
    }

    // The node loses its registration between workspace retirement and bind.
    // Full registration must publish both the staged and surviving workspaces.
    let op = router
        .router_mut()
        .handle_admin_replica_recover(AdminReplicaRecoverReq {
            replica_id: p0_id,
            force_cold: true,
        });
    assert!(op.ok, "{}", op.message);
    let deadline = Instant::now() + Duration::from_secs(15);
    while !node_p
        .replica(p0_id)
        .unwrap()
        .kv_pool()
        .layout_regions()
        .is_empty()
    {
        link.poll();
        router.poll();
        node_p.poll();
        node_d.poll();
        assert!(Instant::now() < deadline, "old workspace was not retired");
    }
    assert!(node_p.reregister().unwrap().is_none());
    while node_p.node_id() == Some(p_node_id) {
        link.poll();
        router.poll();
        node_p.poll();
        node_d.poll();
        assert!(
            node_p.registration_error().is_none(),
            "{:?}",
            node_p.registration_error()
        );
        assert!(
            Instant::now() < deadline,
            "reregister during cold rebuild timed out"
        );
        thread::sleep(Duration::from_millis(2));
    }
    let mut p_ids = node_p.replica_ids();
    p_ids.sort_by_key(|id| id.0);
    let p1_id = p_ids[1];
    for id in p_ids {
        let r = router.router().cluster().replica(id).unwrap();
        assert!(r.healthy);
        for g in &r.workspace_regions {
            assert!(node_p.layouts().ranks(keel_engine::RegionId(g.0)).is_some());
        }
    }

    // Now quarantine p1 (no cold rebuilder) so ALL subsequent Prefill traffic MUST route through
    // the cold-rebuilt p0 and hand off KV across nodes to d0!
    node_p
        .replica(p1_id)
        .unwrap()
        .kv_pool()
        .quarantine_regions();
    let q_deadline = Instant::now() + Duration::from_secs(10);
    while router.router().cluster().replica(p1_id).unwrap().healthy {
        link.poll();
        router.poll();
        node_p.poll();
        node_d.poll();
        assert!(Instant::now() < q_deadline);
        thread::sleep(Duration::from_millis(5));
    }

    let gw_id = gw.id().0;
    // End-to-end PD request MUST succeed using cold-rebuilt p0 -> cross-node transfer -> d0!
    drive_request_to_completion(
        &link,
        &mut router,
        &mut [&mut node_p, &mut node_d],
        &mut gw,
        make_job(10, "tier2-model", &domain, gw_id, "resilience-tier2"),
        Duration::from_secs(10),
    );

    node_p.shutdown(false);
    node_d.shutdown(false);
}

#[test]
fn tier3_circuit_breaker_quarantines_and_admin_recover_restores_replica() {
    let link = Link::new(LinkConfig {
        name: "resilience-tier3".into(),
        ..Default::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let mut router = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );
    let mut gw = link.endpoint("gw", EndpointOpts::default()).unwrap();
    let pool = make_mt_pool();

    let cfg = mock_cfg("tier3-model");
    let domain = CacheDomain::from_capabilities(&cfg.capabilities());
    let fabric = Fabric::new(FabricConfig {
        name: "tier3-node".into(),
        ..Default::default()
    })
    .unwrap();
    let layouts = Arc::new(Layouts::default());

    let (mut replica, slots) = build_inproc_replica(&cfg, &fabric, &layouts, None).unwrap();
    replica.set_recovery_policy(RecoveryPolicy {
        attempts: 1,
        initial_backoff: Duration::from_millis(5),
        max_backoff: Duration::from_millis(20),
        cold_rebuild_attempts: 2,
        circuit_breaker_max_failures: 3,
        circuit_breaker_window: Duration::from_secs(600),
        quarantine_cooldown: None,
    });

    let rebuild_count = Arc::new(AtomicUsize::new(0));
    let cold_rebuilder: ReplicaColdRebuilder = {
        let cfg = cfg.clone();
        let fabric = fabric.clone();
        let layouts = layouts.clone();
        let rebuild_count = rebuild_count.clone();
        Arc::new(move |_role, _tier, _extra| {
            rebuild_count.fetch_add(1, Ordering::SeqCst);
            build_inproc_replica(&cfg, &fabric, &layouts, None)
        })
    };

    let mut node_cfg = NodeMasterConfig::new(router_addr, "loopback:tier3-node");
    node_cfg.heartbeat_interval = Duration::from_millis(50);
    let mut node = NodeMaster::new(
        node_cfg,
        link.clone(),
        link.endpoint("node", EndpointOpts::default()).unwrap(),
        fabric,
        layouts,
        &pool,
        pool.lane("stream").unwrap(),
        Arc::new(DummyOutputFactory::new()),
        vec![],
        vec![ManagedReplicaSpec {
            replica,
            role: ReplicaRole::Hybrid,
            tier: Some(TierId::new("default")),
            ep_name: "h0".into(),
            slots_per_kind: slots,
            role_rebuilder: None,
            cold_rebuilder: Some(cold_rebuilder),
        }],
    )
    .unwrap();

    node.start_register().unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while !node.is_registered() {
        link.poll();
        router.poll();
        node.poll();
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(2));
    }
    let rid = node.replica_ids()[0];

    // Crash #1 and #2 succeed via Tier 2 Cold Rebuild (epoch 1, then epoch 2).
    for expected_epoch in [1u64, 2u64] {
        node.replica(rid).unwrap().kv_pool().quarantine_regions();
        let d = Instant::now() + Duration::from_secs(10);
        loop {
            link.poll();
            router.poll();
            node.poll();
            let rep = router.router().cluster().replica(rid).unwrap();
            if rep.healthy && rep.replica_epoch == expected_epoch {
                break;
            }
            assert!(
                Instant::now() < d,
                "crash #{expected_epoch} cold rebuild timed out"
            );
            thread::sleep(Duration::from_millis(5));
        }
    }
    assert_eq!(rebuild_count.load(Ordering::SeqCst), 2);

    // Crash #3 within the 10-minute window trips the sliding-window circuit breaker (max_failures=3)!
    node.replica(rid).unwrap().kv_pool().quarantine_regions();
    let d = Instant::now() + Duration::from_secs(10);
    loop {
        link.poll();
        router.poll();
        node.poll();
        let status = router.router().admin_cluster_status();
        let rep = &status.nodes[0].replicas[0];
        if !rep.healthy
            && let ReplicaHealthState::Quarantined {
                epoch,
                ref reason,
                failures_in_window,
                hardware_fault,
            } = rep.health_state
        {
            assert_eq!(epoch, 2);
            assert!(
                reason.contains("circuit breaker tripped"),
                "got reason: {reason}"
            );
            assert_eq!(failures_in_window, 3);
            assert!(!hardware_fault);
            break;
        }
        assert!(
            Instant::now() < d,
            "circuit breaker did not quarantine replica"
        );
        thread::sleep(Duration::from_millis(5));
    }
    // Cold rebuild must NOT have run on the 3rd failure because the breaker tripped!
    assert_eq!(rebuild_count.load(Ordering::SeqCst), 2);

    // Now invoke Admin Recover -> Router dispatches RECOVER_REPLICA -> NodeMaster resets breaker,
    // cold-rebuilds, reattaches (epoch=3), and replica resumes serving!
    let op = router
        .router_mut()
        .handle_admin_replica_recover(AdminReplicaRecoverReq {
            replica_id: rid,
            force_cold: false,
        });
    assert!(op.ok, "admin recover rejected: {}", op.message);

    let d = Instant::now() + Duration::from_secs(10);
    loop {
        link.poll();
        router.poll();
        node.poll();
        let rep = router.router().cluster().replica(rid).unwrap();
        if rep.healthy && rep.replica_epoch == 3 {
            assert_eq!(rep.health_state, ReplicaHealthState::Online { epoch: 3 });
            break;
        }
        assert!(Instant::now() < d, "admin recover did not restore replica");
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(rebuild_count.load(Ordering::SeqCst), 3);

    let gw_id = gw.id().0;
    // Verify recovered replica serves a request cleanly!
    drive_request_to_completion(
        &link,
        &mut router,
        &mut [&mut node],
        &mut gw,
        make_job(30, "tier3-model", &domain, gw_id, "resilience-tier3"),
        Duration::from_secs(10),
    );

    node.shutdown(false);
}

#[test]
fn hardware_fault_enters_terminal_quarantine_and_skips_cooldown_probe_while_software_fault_probes_once()
 {
    let link = Link::new(LinkConfig {
        name: "resilience-hwfault".into(),
        ..Default::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let mut router = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );
    let pool = make_mt_pool();

    let cfg = mock_cfg("hwfault-model");
    let fabric = Fabric::new(FabricConfig {
        name: "hwfault-node".into(),
        ..Default::default()
    })
    .unwrap();
    let layouts = Arc::new(Layouts::default());
    let cache = Arc::new(LocalCache::new(Domain::of(&cfg.capabilities())));

    // Replica 0: cold_rebuilder returns CUDA_ERROR_ECC_UNCORRECTABLE (hardware fault!).
    let (mut rep_hw, slots_hw) =
        build_inproc_replica(&cfg, &fabric, &layouts, Some(cache.clone())).unwrap();
    rep_hw.set_recovery_policy(RecoveryPolicy {
        attempts: 1,
        initial_backoff: Duration::from_millis(5),
        max_backoff: Duration::from_millis(10),
        cold_rebuild_attempts: 3, // should stop after attempt 1 on hardware fault!
        circuit_breaker_max_failures: 5,
        circuit_breaker_window: Duration::from_secs(600),
        quarantine_cooldown: Some(Duration::from_millis(40)),
    });
    let hw_attempts = Arc::new(AtomicUsize::new(0));
    let hw_rebuilder: ReplicaColdRebuilder = {
        let hw_attempts = hw_attempts.clone();
        Arc::new(move |_role, _tier, _extra| {
            hw_attempts.fetch_add(1, Ordering::SeqCst);
            Err("CUDA_ERROR_ECC_UNCORRECTABLE on GPU 0 (Xid 48)".into())
        })
    };

    // Replica 1: cold_rebuilder fails once with transient software error, then succeeds on cooldown probe!
    let (mut rep_sw, slots_sw) =
        build_inproc_replica(&cfg, &fabric, &layouts, Some(cache)).unwrap();
    rep_sw.set_recovery_policy(RecoveryPolicy {
        attempts: 1,
        initial_backoff: Duration::from_millis(5),
        max_backoff: Duration::from_millis(10),
        cold_rebuild_attempts: 1,
        circuit_breaker_max_failures: 5,
        circuit_breaker_window: Duration::from_secs(600),
        quarantine_cooldown: Some(Duration::from_millis(40)),
    });
    let sw_attempts = Arc::new(AtomicUsize::new(0));
    let sw_rebuilder: ReplicaColdRebuilder = {
        let cfg = cfg.clone();
        let fabric = fabric.clone();
        let layouts = layouts.clone();
        let sw_attempts = sw_attempts.clone();
        Arc::new(move |_role, _tier, _extra| {
            let n = sw_attempts.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                Err("transient ipc startup failure".into())
            } else {
                build_inproc_replica(&cfg, &fabric, &layouts, None)
            }
        })
    };

    let mut node_cfg = NodeMasterConfig::new(router_addr, "loopback:hwfault-node");
    node_cfg.heartbeat_interval = Duration::from_millis(30);
    let mut node = NodeMaster::new(
        node_cfg,
        link.clone(),
        link.endpoint("node", EndpointOpts::default()).unwrap(),
        fabric,
        layouts,
        &pool,
        pool.lane("stream").unwrap(),
        Arc::new(DummyOutputFactory::new()),
        vec![],
        vec![
            ManagedReplicaSpec {
                replica: rep_hw,
                role: ReplicaRole::Hybrid,
                tier: Some(TierId::new("default")),
                ep_name: "h0".into(),
                slots_per_kind: slots_hw,
                role_rebuilder: None,
                cold_rebuilder: Some(hw_rebuilder),
            },
            ManagedReplicaSpec {
                replica: rep_sw,
                role: ReplicaRole::Hybrid,
                tier: Some(TierId::new("default")),
                ep_name: "h1".into(),
                slots_per_kind: slots_sw,
                role_rebuilder: None,
                cold_rebuilder: Some(sw_rebuilder),
            },
        ],
    )
    .unwrap();

    node.start_register().unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while !node.is_registered() {
        link.poll();
        router.poll();
        node.poll();
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(2));
    }

    let mut ids = node.replica_ids();
    ids.sort_by_key(|r| r.0);
    let hw_id = ids[0];
    let sw_id = ids[1];

    // Trigger failure on both replicas.
    node.replica(hw_id).unwrap().kv_pool().quarantine_regions();
    node.replica(sw_id).unwrap().kv_pool().quarantine_regions();

    // Wait for hw_id to reach Quarantined { hardware_fault: true } and sw_id to auto-recover
    // via its single cooldown probe!
    let wait_deadline = Instant::now() + Duration::from_secs(10);
    let mut hw_quarantined = false;
    let mut sw_recovered = false;
    while !(hw_quarantined && sw_recovered) {
        link.poll();
        router.poll();
        node.poll();
        let hw_rep = router.router().cluster().replica(hw_id).unwrap();
        if let ReplicaHealthState::Quarantined {
            hardware_fault: true,
            ref reason,
            ..
        } = hw_rep.health_state
        {
            assert!(reason.contains("CUDA_ERROR_ECC_UNCORRECTABLE"));
            hw_quarantined = true;
        }
        let sw_rep = router.router().cluster().replica(sw_id).unwrap();
        if sw_rep.healthy && sw_rep.replica_epoch == 1 {
            sw_recovered = true;
        }
        assert!(
            Instant::now() < wait_deadline,
            "timed out (hw_quarantined={hw_quarantined}, sw_recovered={sw_recovered})"
        );
        thread::sleep(Duration::from_millis(5));
    }

    // Pump past multiple cooldown intervals to verify hardware_fault replica is NEVER probed!
    let extra_until = Instant::now() + Duration::from_millis(120);
    while Instant::now() < extra_until {
        link.poll();
        router.poll();
        node.poll();
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        hw_attempts.load(Ordering::SeqCst),
        1,
        "hardware fault must stop immediately after attempt 1 and skip cooldown auto-probe"
    );
    assert_eq!(
        sw_attempts.load(Ordering::SeqCst),
        2,
        "non-hardware fault should run initial attempt + 1 cooldown probe"
    );

    assert!(node.replica(hw_id).unwrap().kv_pool().retirement_complete());
    assert!(
        node.is_drained(),
        "a retired, fully released replica must allow shutdown"
    );

    node.shutdown(false);
}

#[test]
fn prefill_share_barrier_wire_v2_force_encode_and_tune_rejection_atomicity() {
    let link = Link::new(LinkConfig {
        name: "wire-v2-barrier".into(),
        force_encode: true,
        ..Default::default()
    })
    .unwrap();
    let pool = make_mt_pool();

    let router_ep = link.endpoint("router-v2", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let mut router = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );

    let cfg = mock_cfg("wire-v2-model");
    let fabric = Fabric::new(FabricConfig {
        name: "wire-v2-node".into(),
        ..Default::default()
    })
    .unwrap();
    let layouts = Arc::new(Layouts::default());
    let (rep, slots) = build_inproc_replica(&cfg, &fabric, &layouts, None).unwrap();
    let mut node_cfg = NodeMasterConfig::new(router_addr, "loopback:wire-v2-node");
    node_cfg.control_ep = "node-v2".into();
    let mut node = NodeMaster::new(
        node_cfg,
        link.clone(),
        link.endpoint("node-v2", EndpointOpts::default()).unwrap(),
        fabric,
        layouts,
        &pool,
        pool.lane("stream").unwrap(),
        Arc::new(DummyOutputFactory::new()),
        vec![],
        vec![ManagedReplicaSpec {
            replica: rep,
            role: ReplicaRole::Prefill,
            tier: None,
            ep_name: "p0".into(),
            slots_per_kind: slots,
            role_rebuilder: None,
            cold_rebuilder: None,
        }],
    )
    .unwrap();

    // REGISTER_NODE v2 over postcard (`force_encode: true`).
    node.start_register().unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while !node.is_registered() {
        link.poll();
        router.poll();
        node.poll();
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(2));
    }
    let rid = node.replica_ids()[0];
    let nid = node.node_id().unwrap();
    assert!(node.replica(rid).unwrap().prefill_share_barrier());

    let node_state = router.router().cluster().node(nid).unwrap();
    let stamp = keel_router::wire::TuningStamp {
        node_id: nid,
        incarnation: node_state.incarnation,
        assignment_generation: node_state.assignment_generation,
        replica: rid,
        revision: 1,
    };

    // Rejected TUNE_NODE v2 (invalid heartbeat_ms = 0) must NOT partially apply prefill_share_barrier.
    router
        .endpoint()
        .send_notify(
            node.endpoint().addr(),
            &keel_router::wire::TUNE_NODE,
            keel_router::wire::TuneNode {
                stamp,
                settings: keel_router::wire::NodeTuning {
                    heartbeat_ms: Some(0),
                    ..Default::default()
                },
                assembly: None,
                prefill_share_barrier: Some(false),
                preprocess: vec![],
            },
            keel_link::SendOpts::default(),
        )
        .unwrap();
    link.poll();
    node.poll();
    assert!(
        node.replica(rid).unwrap().prefill_share_barrier(),
        "rejected TuneNode must keep previous prefill_share_barrier"
    );

    // Accepted TUNE_NODE v2 applies prefill_share_barrier = false over postcard.
    router
        .endpoint()
        .send_notify(
            node.endpoint().addr(),
            &keel_router::wire::TUNE_NODE,
            keel_router::wire::TuneNode {
                stamp: keel_router::wire::TuningStamp {
                    revision: 2,
                    ..stamp
                },
                settings: Default::default(),
                assembly: None,
                prefill_share_barrier: Some(false),
                preprocess: vec![],
            },
            keel_link::SendOpts::default(),
        )
        .unwrap();
    link.poll();
    node.poll();
    assert!(!node.replica(rid).unwrap().prefill_share_barrier());

    // UPDATE_REPLICA_SCHED_PARAMS v2 restores prefill_share_barrier = true over postcard.
    router
        .endpoint()
        .send_notify(
            node.endpoint().addr(),
            &keel_router::wire::UPDATE_REPLICA_SCHED_PARAMS,
            keel_router::wire::UpdateReplicaSchedParamsCmd {
                replica_id: rid,
                prefill_assembly: None,
                prefill_share_barrier: Some(true),
            },
            keel_link::SendOpts::default(),
        )
        .unwrap();
    link.poll();
    node.poll();
    assert!(node.replica(rid).unwrap().prefill_share_barrier());

    // ADMIN_CLUSTER_STATUS v2 and ADMIN_CLUSTER_SUMMARY v2 over postcard (`force_encode: true`).
    let mut admin = link.endpoint("admin-v2", EndpointOpts::default()).unwrap();
    let status_call = admin
        .call(
            router_addr,
            &keel_router::wire::ADMIN_CLUSTER_STATUS,
            keel_router::wire::AdminClusterStatusReq {},
            keel_link::CallOpts::default(),
        )
        .unwrap();
    let summary_call = admin
        .call(
            router_addr,
            &keel_router::wire::ADMIN_CLUSTER_SUMMARY,
            keel_router::wire::AdminClusterStatusReq {},
            keel_link::CallOpts::default(),
        )
        .unwrap();
    let mut got_status = false;
    let mut got_summary = false;
    let deadline = Instant::now() + Duration::from_secs(5);
    while !got_status || !got_summary {
        link.poll();
        router.poll();
        if let Some(keel_link::Incoming::Reply { call, result }) = admin.poll() {
            if call == status_call {
                let reply = result
                    .unwrap()
                    .take(&keel_router::wire::ADMIN_CLUSTER_STATUS)
                    .unwrap();
                assert_eq!(reply.nodes.len(), 1);
                got_status = true;
            } else if call == summary_call {
                let reply = result
                    .unwrap()
                    .take(&keel_router::wire::ADMIN_CLUSTER_SUMMARY)
                    .unwrap();
                assert_eq!(reply.status.nodes.len(), 1);
                got_summary = true;
            }
        }
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(2));
    }

    node.shutdown(false);
}

trait ReplicaTestExt {
    fn engine_client_mut_for_test_pid(&mut self) -> Option<u32>;
}
impl ReplicaTestExt for Replica {
    fn engine_client_mut_for_test_pid(&mut self) -> Option<u32> {
        self.engine_client_mut().and_then(|c| c.child_id())
    }
}
