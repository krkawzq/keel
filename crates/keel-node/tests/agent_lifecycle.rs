use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use keel_engine::SessionDriver as EngineClient;
use keel_engine::{
    DefaultPolicy, Domain, HostPool, KvPool, KvPoolSpec, Layouts, LocalCache, Replica,
    ReplicaConfig,
};
use keel_engine_mock::{MockConfig, run_slave_conn};
use keel_engine_protocol::{ClientConfig, KindId, SlaveListener};
use keel_link::{Addr, EndpointOpts, EpId, Flush, Link, LinkConfig, Peer, Prio, SendOpts};
use keel_multithread::{LaneConfig, Pool, PoolConfig};
use keel_node::{
    BuiltNodeWorkload, HostPoolAttachment, ManagedReplicaSpec, NodeAgent, NodeAgentConfig,
    StreamOutputFactory, WorkloadContext, WorkloadFactory,
};
use keel_render::{FinishReason, OutputError, OutputEvent, OutputParser, Usage};
use keel_router::policy::defaults::default_policy;
use keel_router::wire::{FENCE_NODE, FenceNodeMsg};
use keel_router::{
    AssignedReplicaSpec, CacheDisposition, CacheDomain, CacheTier, ClusterState, DrainSpec,
    DrainTarget, HardwareInventory, IncarnationId, KvMigrationSpec, NodeAssigner, NodeAssignment,
    NodeCommand, NodeId, NodeLifecycle, NodeState, OperationState, PauseScope, ReplicaRole, Router,
    RouterConfig, RouterEndpoint, StorageScope, TierId,
};
use keel_stream::StreamInit;
use keel_tokenize::{Detokenizer, TokenRole, Tokenizer};
use keel_transport::{Fabric, FabricConfig, HostOpts};
use serde_json::json;

static NEXT_UDS_ID: AtomicU64 = AtomicU64::new(1);

fn spawn_mock_engine_client(cfg: MockConfig) -> EngineClient {
    let id = NEXT_UDS_ID.fetch_add(1, Ordering::Relaxed);
    let path = PathBuf::from(format!(
        "/tmp/keel-agent-test-{}-{id}.sock",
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

struct DropCounterGuard(Arc<AtomicU32>);

impl Drop for DropCounterGuard {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::AcqRel);
    }
}

struct MockWorkloadFactory {
    output_factory: Arc<dyn StreamOutputFactory>,
    builds: Arc<AtomicU32>,
    drops: Arc<AtomicU32>,
    busy: Arc<AtomicBool>,
}

impl WorkloadFactory for MockWorkloadFactory {
    fn build_workload(
        &self,
        assignment: &NodeAssignment,
        ctx: &WorkloadContext<'_>,
    ) -> Result<BuiltNodeWorkload, String> {
        self.builds.fetch_add(1, Ordering::AcqRel);
        let mock_cfg = MockConfig {
            model_id: "mock-agent-model".into(),
            page_tokens: 4,
            vocab_size: 32,
            max_seqs: 4,
            max_queue_depth: 2,
            has_boundary: false,
            has_handoff: true,
            support_spec: false,
            ..MockConfig::default()
        };

        let mut replicas = Vec::new();
        let mut host_pools = Vec::new();
        let mut first_caps = None;

        for rspec in &assignment.replicas {
            let mut client = spawn_mock_engine_client(mock_cfg.clone());
            let caps = client.capabilities().clone();
            let domain = Domain::of(&caps);
            let local_cache = Arc::new(LocalCache::new(domain));
            let kv_pool = KvPool::alloc_and_attach(
                ctx.fabric,
                local_cache.as_ref(),
                ctx.layouts,
                &mut client,
                &KvPoolSpec {
                    every_page_slots: 8,
                    boundary_slots: 0,
                    handoff_slots: 4,
                    align: 64,
                    next_pool: None,
                    ..KvPoolSpec::default()
                },
            )
            .map_err(|e| format!("alloc KvPool: {e}"))?;
            let replica = Replica::open(
                client,
                kv_pool,
                local_cache,
                ctx.fabric.clone(),
                ctx.layouts.clone(),
                Box::new(DefaultPolicy {
                    lookahead: false,
                    ..Default::default()
                }),
                ReplicaConfig {
                    decode_pages: 2,
                    grant_pages: 2,
                    grow_watermark: 1,
                    next_pool: None,
                },
            )
            .map_err(|e| format!("open Replica: {e}"))?;

            if first_caps.is_none() {
                first_caps = Some(caps);
            }
            replicas.push(ManagedReplicaSpec {
                replica,
                role: rspec.role,
                tier: rspec.tier.clone(),
                ep_name: rspec.ep_name.clone(),
                slots_per_kind: vec![8, 4],
                role_rebuilder: None,
                cold_rebuilder: None,
            });
        }

        if assignment.host_local_slots > 0
            && let Some(caps) = first_caps.as_ref()
        {
            let domain = Domain::of(caps);
            let local_cache = Arc::new(LocalCache::new(domain));
            let hp = HostPool::alloc(
                ctx.fabric,
                local_cache.as_ref(),
                ctx.layouts,
                caps,
                assignment.host_local_slots,
                HostOpts::default(),
                64,
            )
            .map_err(|e| format!("alloc HostPool: {e}"))?;
            host_pools.push(HostPoolAttachment {
                pool: hp,
                tier: CacheTier::HostLocal,
                domain: CacheDomain::from_capabilities(caps),
                slots_per_kind: vec![(KindId(0), assignment.host_local_slots)],
                handoff_staging_slots: 0,
                scope: StorageScope::Local,
            });
        }

        let mut options = keel_node::WorkloadOptions::default();
        let preprocess_info = assignment.preprocess.as_ref().map(|spec| {
            let busy = self.busy.clone();
            options.preprocess_load =
                Some(Box::new(move || keel_router::wire::PreprocessLoadReport {
                    headroom: vec![],
                    inflight: if busy.load(Ordering::Acquire) { 3 } else { 0 },
                    queued_bytes: if busy.load(Ordering::Acquire) { 777 } else { 0 },
                    stash_used_bytes: 113,
                    pressure: Default::default(),
                }));
            keel_router::wire::PreprocessWorkerInfo {
                ep_name: spec.ep_name.clone(),
                models: vec![mock_cfg.model_id.clone()],
                cpu_cores: 2,
                stash_capacity_bytes: spec.stash_bytes,
            }
        });
        Ok(BuiltNodeWorkload {
            request_replicas: vec![],
            options,
            replicas,
            host_pools,
            frontier_pools: Vec::new(),
            storage_pools: Vec::new(),
            preprocess_info,
            output_factory: self.output_factory.clone(),
            guard: Some(Box::new(DropCounterGuard(self.drops.clone()))),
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

fn wait_until<P>(
    link: &Link,
    router_ep: &mut RouterEndpoint<keel_router::policy::defaults::DefaultRouterPolicy>,
    timeout: Duration,
    mut pred: P,
) -> bool
where
    P: FnMut(&Router<keel_router::policy::defaults::DefaultRouterPolicy>) -> bool,
{
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        link.poll();
        router_ep.poll();
        if pred(router_ep.router()) {
            return true;
        }
        thread::sleep(Duration::from_millis(5));
    }
    false
}

#[test]
fn node_agent_full_lifecycle_hello_assign_cordon_drain_reassign_deregister() {
    let link = Link::new(LinkConfig {
        name: "agent-lifecycle-cluster".into(),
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

    let router = Router::new(default_policy(), RouterConfig::default());
    let mut router_ep = RouterEndpoint::new(router, link.clone(), router_link_ep);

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
    let open = move |addr: &str| {
        keel_node::connect::build_fabric(
            None,
            "agent-lifecycle-fab",
            Some(addr),
            rdma,
            &nics,
            false,
        )
    };
    let (fabric, address) = open("127.0.0.1:0").unwrap();
    let layouts = Arc::new(Layouts::default());
    let previous_fabric = Arc::downgrade(&fabric);
    let previous_layouts = Arc::downgrade(&layouts);
    let mt_pool = make_mt_pool();
    let stream_lane = mt_pool.lane("stream").expect("stream lane");

    let builds = Arc::new(AtomicU32::new(0));
    let drops = Arc::new(AtomicU32::new(0));
    let busy = Arc::new(AtomicBool::new(true));
    let factory = Arc::new(MockWorkloadFactory {
        busy: busy.clone(),
        output_factory: Arc::new(DummyOutputFactory::new(32)),
        builds: builds.clone(),
        drops: drops.clone(),
    });

    let mut cfg = NodeAgentConfig::new("worker-alpha", router_addr, address.clone());
    cfg.control_ep = "node-alpha".into();
    cfg.heartbeat_interval = Duration::from_millis(30);
    cfg.hello_retry_backoff = Duration::from_millis(20);
    cfg.inventory = HardwareInventory {
        cpu_cores: 8,
        host_mem_bytes: 16 << 30,
        ..HardwareInventory::default()
    };

    let agent = NodeAgent::new(
        cfg,
        link.clone(),
        fabric,
        layouts,
        mt_pool,
        stream_lane,
        factory,
    )
    .expect("create NodeAgent")
    .with_assignment_transport(move || {
        let (fabric, bound) = open(&address)?;
        assert_eq!(bound, address);
        Ok((fabric, Arc::new(Layouts::default())))
    });

    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_clone = shutdown.clone();
    let registered = agent.registration_probe();
    assert!(!registered());
    let agent_thread = thread::spawn(move || agent.run(shutdown_clone));

    // 1. Wait for NODE_HELLO -> node enters Stopped standby.
    assert!(
        wait_until(&link, &mut router_ep, Duration::from_secs(5), |r| {
            registered()
                && r.cluster()
                    .node_by_name("worker-alpha")
                    .and_then(|id| r.cluster().node(id))
                    .is_some_and(|n| {
                        n.lifecycle == NodeLifecycle::Stopped && n.incarnation != IncarnationId(0)
                    })
        }),
        "node did not complete NODE_HELLO"
    );
    let node_id = router_ep
        .router()
        .cluster()
        .node_by_name("worker-alpha")
        .expect("node_id");

    // 2. Push first assignment (Prefill replica + HostLocal pool) -> ASSIGN_NODE_SPEC -> REGISTER_NODE -> Active.
    let assign_1 = NodeAssignment {
        generation: 1,
        replicas: vec![AssignedReplicaSpec {
            role: ReplicaRole::Prefill,
            tier: None,
            execution: keel_router::MemberAssignment::local(1, vec![]),
            ep_name: "p0".into(),
            extra_config_json: String::new(),
        }],
        host_local_slots: 4,
        preprocess: Some(keel_router::AssignedPreprocessSpec {
            ep_name: "preprocess".into(),
            chunk_cache_bytes: 0,
            stash_bytes: 1024,
            extra_config_json: String::new(),
        }),
        ..NodeAssignment::default()
    };
    router_ep
        .router_mut()
        .submit_command(node_id, NodeCommand::Start(Some(assign_1)))
        .expect("assign first workload");

    assert!(
        wait_until(&link, &mut router_ep, Duration::from_secs(5), |r| {
            r.cluster().node(node_id).is_some_and(|n| {
                n.lifecycle == NodeLifecycle::Active
                    && n.healthy
                    && n.assignment_generation == 1
                    && n.replica_ids.len() == 1
            })
        }),
        "node did not become Active for generation 1"
    );
    assert_eq!(builds.load(Ordering::Acquire), 1);
    assert_eq!(drops.load(Ordering::Acquire), 0);

    assert!(
        wait_until(&link, &mut router_ep, Duration::from_secs(5), |r| {
            r.cluster()
                .preprocess_worker(node_id)
                .is_some_and(|worker| {
                    worker.load.inflight == 3
                        && worker.load.queued_bytes == 777
                        && worker.load.stash_used_bytes == 113
                })
        }),
        "managed worker metrics were not included in the heartbeat"
    );

    // 3. Cordon -> SET_NODE_DRAIN { draining: true } -> replica reports draining=true & free_kv_slots=0.
    router_ep
        .router_mut()
        .submit_command(node_id, NodeCommand::Cordon)
        .expect("cordon");
    assert!(
        wait_until(&link, &mut router_ep, Duration::from_secs(5), |r| {
            let Some(n) = r.cluster().node(node_id) else {
                return false;
            };
            n.lifecycle == NodeLifecycle::Cordoned
                && n.replica_ids.iter().all(|&rid| {
                    r.cluster()
                        .replica(rid)
                        .is_some_and(|rep| rep.draining && rep.admin_draining)
                })
        }),
        "node did not observe SET_NODE_DRAIN(true)"
    );

    // 4. Uncordon -> SET_NODE_DRAIN { draining: false } -> Active and draining cleared.
    router_ep
        .router_mut()
        .submit_command(node_id, NodeCommand::Resume)
        .expect("uncordon");
    assert!(
        wait_until(&link, &mut router_ep, Duration::from_secs(5), |r| {
            let Some(n) = r.cluster().node(node_id) else {
                return false;
            };
            n.lifecycle == NodeLifecycle::Active
                && n.replica_ids.iter().all(|&rid| {
                    r.cluster()
                        .replica(rid)
                        .is_some_and(|rep| !rep.draining && !rep.admin_draining)
                })
        }),
        "node did not observe SET_NODE_DRAIN(false)"
    );

    // The local barrier holds until the worker finishes, even with no
    // router-side inference jobs. A pause retains both model and regions.
    let original = router_ep.router().cluster().node(node_id).unwrap().clone();
    let pause = router_ep
        .router_mut()
        .submit_command(
            node_id,
            NodeCommand::Pause(
                PauseScope::All,
                DrainSpec {
                    target: DrainTarget::Paused,
                    cache: CacheDisposition::Retain,
                    ..Default::default()
                },
            ),
        )
        .unwrap();
    assert!(wait_until(
        &link,
        &mut router_ep,
        Duration::from_secs(5),
        |r| {
            r.cluster().node(node_id).is_some_and(|n| {
                n.last_heartbeat > original.last_heartbeat && n.lifecycle == NodeLifecycle::Draining
            })
        }
    ));
    assert!(
        !router_ep
            .router()
            .operation(pause)
            .unwrap()
            .state
            .terminal()
    );
    busy.store(false, Ordering::Release);
    assert!(wait_until(
        &link,
        &mut router_ep,
        Duration::from_secs(5),
        |r| { r.operation(pause).unwrap().state == OperationState::Succeeded }
    ));
    let paused = router_ep.router().cluster().node(node_id).unwrap();
    assert_eq!(paused.lifecycle, NodeLifecycle::Paused);
    assert!(previous_fabric.upgrade().is_some());
    assert!(previous_layouts.upgrade().is_some());
    assert_eq!(paused.replica_ids, original.replica_ids);
    assert_eq!(paused.region_ids, original.region_ids);
    router_ep
        .router_mut()
        .submit_command(node_id, NodeCommand::Resume)
        .unwrap();
    assert!(wait_until(
        &link,
        &mut router_ep,
        Duration::from_secs(5),
        |r| {
            r.cluster()
                .replica(original.replica_ids[0])
                .is_some_and(|rep| !rep.is_draining())
        }
    ));
    assert_eq!(builds.load(Ordering::Acquire), 1);
    assert_eq!(drops.load(Ordering::Acquire), 0);

    router_ep
        .router_mut()
        .submit_command(
            node_id,
            NodeCommand::Drain(DrainSpec {
                target: DrainTarget::WorkloadStopped,
                migration: Some(KvMigrationSpec {
                    max_tier: None,
                    ..Default::default()
                }),
                timeout_ms: Some(5_000),
                ..Default::default()
            }),
        )
        .expect("drain");
    assert!(
        wait_until(&link, &mut router_ep, Duration::from_secs(5), |r| {
            drops.load(Ordering::Acquire) == 1
                && r.cluster().node(node_id).is_some_and(|n| {
                    n.lifecycle == NodeLifecycle::Stopped && n.replica_ids.is_empty()
                })
        }),
        "node did not stop workload 1 on drain"
    );
    assert!(previous_fabric.upgrade().is_none());
    assert!(previous_layouts.upgrade().is_none());

    // 6. Reassign to generation 2 (Decode replica) -> second workload materializes and becomes Active.
    let assign_2 = NodeAssignment {
        generation: 2,
        replicas: vec![AssignedReplicaSpec {
            role: ReplicaRole::Decode,
            tier: Some(TierId::new("standard")),
            execution: keel_router::MemberAssignment::local(1, vec![]),
            ep_name: "d0".into(),
            extra_config_json: String::new(),
        }],
        host_local_slots: 0,
        ..NodeAssignment::default()
    };
    router_ep
        .router_mut()
        .submit_command(node_id, NodeCommand::Start(Some(assign_2)))
        .expect("reassign gen 2");

    assert!(
        wait_until(&link, &mut router_ep, Duration::from_secs(5), |r| {
            r.cluster().node(node_id).is_some_and(|n| {
                n.lifecycle == NodeLifecycle::Active
                    && n.healthy
                    && n.assignment_generation == 2
                    && n.replica_ids.len() == 1
                    && r.cluster()
                        .replica(n.replica_ids[0])
                        .is_some_and(|rep| rep.role == ReplicaRole::Decode)
            })
        }),
        "node did not become Active with Decode replica on gen 2"
    );
    assert_eq!(builds.load(Ordering::Acquire), 2);
    assert!(
        router_ep
            .router()
            .cluster()
            .preprocess_worker(node_id)
            .is_none()
    );

    // Delayed stops from the previous assignment must leave this decoder serving.
    let target = Addr {
        peer: Peer::LOCAL,
        ep: EpId::of("node-alpha"),
    };
    let other = link.endpoint("other", EndpointOpts::default()).unwrap();
    for (sender, incarnation, generation) in [
        (router_ep.endpoint(), original.incarnation, 1),
        (router_ep.endpoint(), IncarnationId(0), 2),
        (&other, original.incarnation, 2),
    ] {
        sender
            .send(
                target,
                &keel_router::wire::STOP_WORKLOAD,
                keel_router::wire::StopWorkloadMsg {
                    node_id,
                    incarnation,
                    generation,
                    reason: "delayed stop".into(),
                },
                SendOpts::default(),
            )
            .unwrap();
    }
    let after = Instant::now() + Duration::from_millis(60);
    assert!(wait_until(
        &link,
        &mut router_ep,
        Duration::from_secs(5),
        |r| {
            r.cluster()
                .node(node_id)
                .is_some_and(|n| n.assignment_generation == 2 && n.last_heartbeat > after)
        }
    ));
    assert_eq!(drops.load(Ordering::Acquire), 1);

    router_ep
        .router_mut()
        .submit_command(
            node_id,
            NodeCommand::Drain(DrainSpec {
                target: DrainTarget::Deregistered,
                cache: CacheDisposition::Discard,
                ..Default::default()
            }),
        )
        .expect("deregister");

    let deadline = Instant::now() + Duration::from_secs(5);
    while !agent_thread.is_finished() && Instant::now() < deadline {
        link.poll();
        router_ep.poll();
        thread::sleep(Duration::from_millis(5));
    }
    assert!(
        agent_thread.is_finished(),
        "NodeAgent did not exit on SHUTDOWN_NODE"
    );
    agent_thread
        .join()
        .expect("join agent thread")
        .expect("NodeAgent exited with error");
    assert!(!registered());
    assert_eq!(drops.load(Ordering::Acquire), 2);
}

struct AutoAssigner {
    next_gen: u64,
}

impl NodeAssigner for AutoAssigner {
    fn plan_node_assignment(
        &mut self,
        _node: &NodeState,
        _cluster: &ClusterState,
    ) -> Option<NodeAssignment> {
        let generation = self.next_gen;
        self.next_gen += 1;
        Some(NodeAssignment {
            generation,
            replicas: vec![AssignedReplicaSpec {
                role: ReplicaRole::Prefill,
                tier: None,
                execution: keel_router::MemberAssignment::local(1, vec![]),
                ep_name: "p0".into(),
                extra_config_json: String::new(),
            }],
            host_local_slots: 0,
            ..NodeAssignment::default()
        })
    }
}

#[test]
fn node_agent_fenced_tears_down_and_reregisters_with_fresh_incarnation() {
    let link = Link::new(LinkConfig {
        name: "agent-fence-cluster".into(),
        ..LinkConfig::default()
    })
    .expect("link");
    let mut router_link_ep = link
        .endpoint("router", EndpointOpts::default())
        .expect("router ep");
    let router_addr = Addr {
        peer: Peer::LOCAL,
        ep: router_link_ep.id(),
    };

    let router = Router::new(default_policy(), RouterConfig::default())
        .with_node_assigner(AutoAssigner { next_gen: 1 });

    let fabric = Fabric::new(FabricConfig {
        name: "agent-fence-fab".into(),
        ..FabricConfig::default()
    })
    .expect("fabric");
    let layouts = Arc::new(Layouts::default());
    let mt_pool = make_mt_pool();
    let stream_lane = mt_pool.lane("stream").expect("stream lane");

    let builds = Arc::new(AtomicU32::new(0));
    let drops = Arc::new(AtomicU32::new(0));
    let factory = Arc::new(MockWorkloadFactory {
        busy: Arc::new(AtomicBool::new(false)),
        output_factory: Arc::new(DummyOutputFactory::new(32)),
        builds: builds.clone(),
        drops: drops.clone(),
    });

    let mut cfg = NodeAgentConfig::new("worker-fence", router_addr, "loopback:agent-fence-fab");
    cfg.control_ep = "node-fence".into();
    cfg.heartbeat_interval = Duration::from_millis(50);
    cfg.hello_retry_backoff = Duration::from_millis(20);

    let agent = NodeAgent::new(
        cfg,
        link.clone(),
        fabric,
        layouts,
        mt_pool,
        stream_lane,
        factory,
    )
    .expect("create NodeAgent");

    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_clone = shutdown.clone();
    let agent_thread = thread::spawn(move || agent.run(shutdown_clone));

    // An expired HELLO reply and a group retirement can leave the Link
    // session alive. The retry must obtain a fresh physical identity.
    let Some(keel_link::Incoming::Request(request)) =
        router_link_ep.poll_timeout(Some(Duration::from_secs(5)))
    else {
        panic!("missing first HELLO");
    };
    let (hello, respond) = request.take(&keel_router::wire::NODE_HELLO).unwrap();
    respond
        .reject(keel_router::wire::OBSOLETE_ASSIGNMENT)
        .unwrap();
    let mut router_ep = RouterEndpoint::new(router, link.clone(), router_link_ep);

    assert!(
        wait_until(&link, &mut router_ep, Duration::from_secs(5), |r| {
            r.cluster()
                .node_by_name("worker-fence")
                .and_then(|id| r.cluster().node(id))
                .is_some_and(|n| n.lifecycle == NodeLifecycle::Active && n.healthy)
        }),
        "node did not become Active initially"
    );
    let (node_id_1, inc_1): (NodeId, IncarnationId) = {
        let id = router_ep
            .router()
            .cluster()
            .node_by_name("worker-fence")
            .unwrap();
        let node = router_ep.router().cluster().node(id).unwrap();
        (id, node.incarnation)
    };
    assert!(inc_1 > hello.incarnation);

    // Inject FENCE_NODE for the current incarnation.
    let node_ctrl_addr = Addr {
        peer: Peer::LOCAL,
        ep: EpId::of("node-fence"),
    };
    router_ep
        .endpoint()
        .send(
            node_ctrl_addr,
            &FENCE_NODE,
            FenceNodeMsg {
                node_id: node_id_1,
                incarnation: inc_1,
                reason: "simulated split-brain fence".into(),
            },
            SendOpts {
                prio: Prio::Urgent,
                flush: Flush::Now,
            },
        )
        .expect("send FENCE_NODE");

    // Agent must tear down workload 1, mint a strictly newer IncarnationId, re-handshake via
    // NODE_HELLO, receive a fresh assignment, and become Active again.
    assert!(
        wait_until(&link, &mut router_ep, Duration::from_secs(5), |r| {
            drops.load(Ordering::Acquire) >= 1
                && r.cluster()
                    .node_by_name("worker-fence")
                    .and_then(|id| r.cluster().node(id))
                    .is_some_and(|n| {
                        n.lifecycle == NodeLifecycle::Active && n.healthy && n.incarnation > inc_1
                    })
        }),
        "node did not recover with a fresh IncarnationId after FENCE_NODE"
    );
    assert_eq!(builds.load(Ordering::Acquire), 2);
    assert_eq!(drops.load(Ordering::Acquire), 1);

    // The terminating agent must request a master-directed shutdown.
    shutdown.store(true, Ordering::Release);
    let deadline = Instant::now() + Duration::from_secs(5);
    while !agent_thread.is_finished() && Instant::now() < deadline {
        link.poll();
        router_ep.poll();
        thread::sleep(Duration::from_millis(5));
    }
    assert!(
        agent_thread.is_finished(),
        "shutdown barrier did not complete"
    );
    assert!(router_ep.router().operations().any(|op| {
        op.origin == keel_router::OperationOrigin::NodeAgent
            && op.state == OperationState::Succeeded
    }));
    agent_thread
        .join()
        .expect("join agent thread")
        .expect("NodeAgent exit");
    assert_eq!(drops.load(Ordering::Acquire), 2);
}
