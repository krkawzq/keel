//! Wave 2 control-plane, node lifecycle, selective-tier KV migration, and failover tests.

use std::collections::BTreeMap;
use std::time::Duration;

mod fixtures;
use fixtures::{make_job, register_req, test_caps};
use keel_engine_protocol::KindId;
use keel_link::{CallOpts, EndpointOpts, EpId, Incoming, Link, LinkConfig, SendOpts};
use keel_router::wire::{
    ADMIN_CLUSTER_STATUS, AdminClusterStatusReq, CHUNK_REGISTER, CHUNK_SNAPSHOT, ChunkMode,
    ChunkPeerWire, ChunkRegisterReq, ChunkSnapshotReq, FENCE_NODE, FinishLeaseMsg,
    HostPoolRegistration, MANAGEMENT, ManagementReq, NODE_HEARTBEAT, NODE_HELLO, NodeHeartbeatMsg,
    NodeHelloReq, PrefillDoneMsg, PreprocessWorkerInfo, REGISTER_NODE, ReclaimDoneMsg,
    RegisterNodeReq, ReplicaLoadReport, ReplicaRegistration,
};
use keel_router::{
    AdmitParams, AssignedReplicaSpec, CacheDomain, CacheTier, ClusterState, GpuInfo, HandoffDesc,
    HardwareInventory, HeartbeatOutcome, IncarnationId, KvMigrationSpec, MigrationTargetPolicy,
    NodeAssignment, NodeId, NodeLifecycle, NodeState, PageKey, PreprocessedJob, PromptUsage,
    RegionId, ReplicaRole, ReqId, Router, RouterAction, RouterConfig, RouterEndpoint, StorageScope,
    TierId, defaults,
};

fn host_pool_reg(
    tier: CacheTier,
    domain: &CacheDomain,
    slots: u32,
    scope: StorageScope,
) -> HostPoolRegistration {
    HostPoolRegistration {
        tier,
        domain: domain.clone(),
        slots_per_kind: vec![(KindId(0), slots)],
        exports: Vec::new(),
        handoff_staging_slots: 0,
        staging_exports: Vec::new(),
        scope,
    }
}

fn sample_inventory(gpu_count: u32) -> HardwareInventory {
    HardwareInventory {
        gpus: (0..gpu_count)
            .map(|i| GpuInfo {
                ordinal: i,
                device_id: format!("gpu-{i}"),
                name: "example-gpu".into(),
                vram_bytes: 141 << 30,
            })
            .collect(),
        cpu_cores: 32,
        host_mem_bytes: 256 << 30,
        host_kv_budget_bytes: 64 << 30,
        storage_volumes: Vec::new(),
        rdma_nics: vec!["nic0".into()],
        extensions: BTreeMap::new(),
        has_preprocess_cap: true,
    }
}

#[test]
fn inventory_preserves_extensions_and_preprocess_capability() {
    for has_preprocess_cap in [false, true] {
        let mut inventory = sample_inventory(1);
        inventory.has_preprocess_cap = has_preprocess_cap;
        for key in [None, Some("example.socket"), Some("example.mode")] {
            if let Some(key) = key {
                inventory.extensions.insert(key.into(), key.to_owned());
            }
            let bytes = postcard::to_stdvec(&inventory).unwrap();
            assert_eq!(
                postcard::from_bytes::<HardwareInventory>(&bytes).unwrap(),
                inventory
            );
        }
    }
}

fn seal_pages_in_pool(
    router: &mut Router<defaults::DefaultRouterPolicy>,
    domain: &CacheDomain,
    workspace_pool: keel_router::PoolId,
    dst_node: NodeId,
    keys: &[PageKey],
) {
    let (cluster, cache) = router.cluster_and_cache_mut();
    let admitted = cache
        .admit(
            cluster,
            &AdmitParams {
                domain,
                workspace: workspace_pool,
                dst_node,
                keys,
                max_use_pages: 0,
                need_boundary: &[],
                total_pages: keys.len() as u32,
                private_slots: &[],
                snapshots: None,
                accounted_pages: 0,
            },
            |_, _| None,
        )
        .expect("admit for sealing");
    for &k in keys {
        cache.seal(admitted.lease, k, &[]).unwrap();
    }
    cache.release(admitted.lease).unwrap();
}

#[test]
fn managed_node_hello_assign_register_reassign_deregister_lifecycle() {
    let mut router = Router::new(defaults::default_policy(), RouterConfig::default())
        .with_node_assigner(|node: &NodeState, _cluster: &ClusterState| {
            let gpu_count = node.inventory.as_ref().map_or(0, |inv| inv.gpus.len());
            if gpu_count == 0 {
                return None;
            }
            Some(NodeAssignment {
                max_outbound_pending_frames: None,
                max_outbound_pending_bytes: None,
                generation: 1,
                replicas: vec![AssignedReplicaSpec {
                    role: ReplicaRole::Prefill,
                    tier: None,
                    execution: {
                        let mut local = keel_router::MemberAssignment::local(
                            gpu_count as u32,
                            vec!["gpu-0".into()],
                        );
                        local.group.parallelism.axes.insert("lane".into(), 1);
                        local
                    },
                    ep_name: "p0".into(),
                    extra_config_json: "{\"custom\":true}".into(),
                }],
                host_local_slots: 16,
                host_local_bytes: 16 << 20,
                host_pool_slots: 0,
                host_pool_bytes: 0,
                host_local_frontier_bytes: 0,
                host_pool_frontier_bytes: 0,
                handoff_staging_slots: 4,
                storages: Vec::new(),
                preprocess: None,
                model_config_json: "{\"model\":\"generic\"}".into(),
            })
        });

    let caps = test_caps("generic-model", 8);
    let domain = CacheDomain::from_capabilities(&caps);

    // 1. GPU node says NODE_HELLO -> receives initial assignment & Starting lifecycle.
    let hello_gpu = router
        .on_node_hello(
            NodeHelloReq {
                await_controller: false,
                node_name: "gpu-worker-1".into(),
                proc_name: "gpu-worker-1".into(),
                control_ep: "node".into(),
                link_addr: Some("tcp:192.0.2.10:8000".into()),
                transport_peer_addr: "192.0.2.10:9000".into(),
                incarnation: IncarnationId(100),
                labels: BTreeMap::from([("rack".into(), "r1".into())]),
                role_hint: Some("prefill".into()),
                inventory: sample_inventory(1),
            },
            None,
            Some(keel_link::Addr {
                peer: keel_link::Peer::LOCAL,
                ep: EpId::of("node"),
            }),
        )
        .unwrap();
    assert_eq!(hello_gpu.lifecycle, NodeLifecycle::Starting);
    assert_eq!(hello_gpu.incarnation, IncarnationId(100));
    assert!(hello_gpu.assignment.is_some());
    assert_eq!(hello_gpu.assignment.as_ref().unwrap().generation, 1);

    // Mismatched incarnation on managed REGISTER_NODE must be rejected.
    let bad_reg = router.register_node(
        RegisterNodeReq {
            node_id: Some(hello_gpu.node_id),
            incarnation: IncarnationId(999),
            assignment_generation: 1,
            ..register_req("gpu-worker-1", None, Vec::new(), Vec::new())
        },
        None,
        None,
    );
    assert!(bad_reg.is_err());

    // Matching incarnation transitions Starting -> Active and reuses node_id.
    let reg_gpu = router
        .register_node(
            RegisterNodeReq {
                node_id: Some(hello_gpu.node_id),
                incarnation: IncarnationId(100),
                assignment_generation: 1,
                ..register_req(
                    "gpu-worker-1",
                    None,
                    vec![host_pool_reg(
                        CacheTier::HostLocal,
                        &domain,
                        8,
                        StorageScope::Local,
                    )],
                    vec![ReplicaRegistration::Managed(
                        keel_router::wire::ManagedRegistration {
                            base_slots_per_kind: vec![],
                            active_slots_per_kind: vec![],
                            receipt: None,
                            role: ReplicaRole::Prefill,
                            tier: None,
                            ep_name: "p0".into(),
                            capabilities: caps.clone(),
                            slots_per_kind: vec![8],
                            exports: Vec::new(),
                        },
                    )],
                )
            },
            None,
            None,
        )
        .unwrap();
    assert_eq!(reg_gpu.node_id, hello_gpu.node_id);
    let p = router
        .cluster()
        .replica(reg_gpu.replicas[0].replica_id)
        .unwrap();
    assert_eq!(p.parallelism.axes.get("lane"), Some(&1));
    let node = router.cluster().node(hello_gpu.node_id).unwrap();
    assert_eq!(node.lifecycle, NodeLifecycle::Active);
    assert_eq!(node.name, "gpu-worker-1");
    assert_eq!(node.labels.get("rack").map(String::as_str), Some("r1"));

    let id = router
        .submit_command(
            hello_gpu.node_id,
            keel_router::NodeCommand::Drain(keel_router::DrainSpec {
                cache: keel_router::CacheDisposition::Discard,
                ..Default::default()
            }),
        )
        .unwrap();
    let barrier = router
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::PrepareStop { msg, .. } => Some(msg),
            _ => None,
        })
        .unwrap();
    assert_eq!(id, barrier.operation);
    router.on_stop_ready(barrier);
    assert_eq!(
        router.cluster().node(hello_gpu.node_id).unwrap().lifecycle,
        NodeLifecycle::Stopping
    );
    router.on_workload_stopped(
        keel_router::wire::WorkloadStoppedMsg {
            node_id: hello_gpu.node_id,
            incarnation: hello_gpu.incarnation,
            generation: 1,
        },
        None,
    );
    assert_eq!(
        router.operation(id).unwrap().state,
        keel_router::OperationState::Succeeded
    );
    let actions = router.take_actions();
    assert!(actions.iter().any(|a| matches!(
        a,
        RouterAction::StopWorkload { node_id, msg }
            if *node_id == hello_gpu.node_id && msg.generation == 1
    )));
    assert_eq!(
        router.cluster().node(hello_gpu.node_id).unwrap().lifecycle,
        NodeLifecycle::Stopped
    );
    assert!(
        router
            .cluster()
            .node(hello_gpu.node_id)
            .unwrap()
            .replica_ids
            .is_empty()
    );

    // Reassign bumps generation to 2 and emits AssignNodeSpec.
    router
        .submit_command(
            hello_gpu.node_id,
            keel_router::NodeCommand::Start(Some(NodeAssignment {
                generation: 0,
                replicas: vec![AssignedReplicaSpec {
                    role: ReplicaRole::Decode,
                    tier: Some(TierId::new("fast")),
                    execution: keel_router::MemberAssignment::local(1, vec!["gpu-0".into()]),
                    ep_name: "d0".into(),
                    extra_config_json: String::new(),
                }],
                ..NodeAssignment::default()
            })),
        )
        .unwrap();
    let new_gen = router
        .cluster()
        .node(hello_gpu.node_id)
        .unwrap()
        .assignment_generation;
    assert_eq!(new_gen, 2);
    let late_registration = RegisterNodeReq {
        node_id: Some(hello_gpu.node_id),
        incarnation: hello_gpu.incarnation,
        assignment_generation: 1,
        ..register_req("gpu-worker-1", None, Vec::new(), Vec::new())
    };
    assert!(router.register_node(late_registration, None, None).is_err());
    assert_eq!(
        router
            .cluster()
            .node(hello_gpu.node_id)
            .unwrap()
            .assignment_generation,
        2
    );
    assert_eq!(
        router.cluster().node(hello_gpu.node_id).unwrap().lifecycle,
        NodeLifecycle::Starting
    );
    let actions = router.take_actions();
    assert!(actions.iter().any(|a| matches!(
        a,
        RouterAction::AssignNodeSpec { node_id, cmd }
            if *node_id == hello_gpu.node_id
                && cmd.incarnation == IncarnationId(100)
                && cmd.assignment.generation == 2
    )));

    // A failed build leaves the agent available for another assignment.
    router.on_workload_stopped(
        keel_router::wire::WorkloadStoppedMsg {
            node_id: hello_gpu.node_id,
            incarnation: hello_gpu.incarnation,
            generation: new_gen,
        },
        None,
    );
    assert_eq!(
        router.cluster().node(hello_gpu.node_id).unwrap().lifecycle,
        NodeLifecycle::Stopped
    );

    // 2. CPU-only node gets no initial assignment -> Stopped; deregister removes it & sends ShutdownNode.
    let hello_cpu = router
        .on_node_hello(
            NodeHelloReq {
                await_controller: false,
                node_name: "cpu-worker-1".into(),
                proc_name: "cpu-worker-1".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "192.0.2.11:9000".into(),
                incarnation: IncarnationId(200),
                labels: BTreeMap::new(),
                role_hint: None,
                inventory: sample_inventory(0),
            },
            None,
            Some(keel_link::Addr {
                peer: keel_link::Peer::LOCAL,
                ep: EpId::of("node"),
            }),
        )
        .unwrap();
    assert_eq!(hello_cpu.lifecycle, NodeLifecycle::Stopped);
    assert!(hello_cpu.assignment.is_none());

    router
        .submit_command(
            hello_cpu.node_id,
            keel_router::NodeCommand::Drain(keel_router::DrainSpec {
                target: keel_router::DrainTarget::Deregistered,
                ..Default::default()
            }),
        )
        .unwrap();
    assert!(router.cluster().node(hello_cpu.node_id).is_none());
    let actions = router.take_actions();
    assert!(actions.iter().any(|a| matches!(
        a,
        RouterAction::ShutdownNode { msg, .. } if msg.node_id == hello_cpu.node_id
    )));
}

#[test]
fn shared_multi_node_host_pool_and_storage_merge_on_register_node() {
    let mut router = Router::new(defaults::default_policy(), RouterConfig::default());
    let caps = test_caps("model-x", 4);
    let domain = CacheDomain::from_capabilities(&caps);

    let n1 = router
        .register_node(
            register_req(
                "node-1",
                None,
                vec![
                    host_pool_reg(CacheTier::HostPool, &domain, 6, StorageScope::Local),
                    host_pool_reg(
                        CacheTier::Storage { priority: 0 },
                        &domain,
                        10,
                        StorageScope::Local,
                    ),
                ],
                Vec::new(),
            ),
            None,
            None,
        )
        .unwrap();
    let n2 = router
        .register_node(
            register_req(
                "node-2",
                None,
                vec![
                    host_pool_reg(CacheTier::HostPool, &domain, 6, StorageScope::Local),
                    host_pool_reg(
                        CacheTier::Storage { priority: 0 },
                        &domain,
                        10,
                        StorageScope::Local,
                    ),
                ],
                Vec::new(),
            ),
            None,
            None,
        )
        .unwrap();

    // Both nodes share one cluster HostPool PoolId and one Storage(0) PoolId.
    let hp_pool_1 = n1.host_pools[0].0;
    let hp_pool_2 = n2.host_pools[0].0;
    let st_pool_1 = n1.host_pools[1].0;
    let st_pool_2 = n2.host_pools[1].0;
    assert_eq!(hp_pool_1, hp_pool_2);
    assert_eq!(st_pool_1, st_pool_2);
    assert_ne!(n1.host_pools[0].1[0].1, n2.host_pools[0].1[0].1);

    assert_eq!(
        router.cache().pool_kind_quota(hp_pool_1, KindId(0)),
        Some(12)
    );
    assert_eq!(
        router.cache().pool_kind_quota(st_pool_1, KindId(0)),
        Some(20)
    );

    // Cordoning Node 1 leaves Node 2's 6 slots writable in the shared HostPool.
    router
        .submit_command(n1.node_id, keel_router::NodeCommand::Cordon)
        .unwrap();
    assert_eq!(router.cache().pool_available_min(hp_pool_1), Some(6));
    assert!(
        router
            .cluster()
            .is_host_pool_healthy(router.cluster().host_pool(hp_pool_1).unwrap())
    );
}

#[test]
fn cordon_blocks_all_roles_and_writes_preserves_reads_and_resists_heartbeat_override() {
    let mut router = Router::new(defaults::default_policy(), RouterConfig::default());
    let caps = test_caps("model-cordon", 4);
    let domain = CacheDomain::from_capabilities(&caps);

    let make_full_node = |proc_name: &str, ep_suffix: &str| {
        register_req(
            proc_name,
            Some(PreprocessWorkerInfo {
                ep_name: format!("pp-{ep_suffix}"),
                models: vec!["model-cordon".into()],
                cpu_cores: 8,
                stash_capacity_bytes: 1 << 20,
            }),
            vec![host_pool_reg(
                CacheTier::HostLocal,
                &domain,
                8,
                StorageScope::Local,
            )],
            vec![
                ReplicaRegistration::Managed(keel_router::wire::ManagedRegistration {
                    base_slots_per_kind: vec![],
                    active_slots_per_kind: vec![],
                    receipt: None,
                    role: ReplicaRole::Prefill,
                    tier: None,
                    ep_name: format!("p-{ep_suffix}"),
                    capabilities: caps.clone(),
                    slots_per_kind: vec![8],
                    exports: Vec::new(),
                }),
                ReplicaRegistration::Managed(keel_router::wire::ManagedRegistration {
                    base_slots_per_kind: vec![],
                    active_slots_per_kind: vec![],
                    receipt: None,
                    role: ReplicaRole::Decode,
                    tier: Some(TierId::new("fast")),
                    ep_name: format!("d-{ep_suffix}"),
                    capabilities: caps.clone(),
                    slots_per_kind: vec![8],
                    exports: Vec::new(),
                }),
            ],
        )
    };

    let n1 = router
        .register_node(make_full_node("node-1", "1"), None, None)
        .unwrap();
    let n2 = router
        .register_node(make_full_node("node-2", "2"), None, None)
        .unwrap();

    // Seal 2 pages on Node 1's Prefill GPU workspace so we can verify reads survive cordon.
    let keys = [PageKey(101), PageKey(102)];
    seal_pages_in_pool(
        &mut router,
        &domain,
        n1.replicas[0].workspace().unwrap().workspace_pool,
        n1.node_id,
        &keys,
    );

    // Cordon Node 1.
    router
        .submit_command(n1.node_id, keel_router::NodeCommand::Cordon)
        .unwrap();
    let actions = router.take_actions();
    assert!(actions.iter().any(|a| matches!(
        a,
        RouterAction::SetNodeDrain { node_id, msg } if *node_id == n1.node_id && msg.draining
    )));

    // 1. Preprocess, Prefill, Decode all exclude Node 1.
    let pp = router
        .locate_preprocess(&keel_router::wire::LocatePreprocessReq {
            tier: Default::default(),
            model_id: Some("model-cordon".into()),
            body_bytes: 1024,
            has_media_hint: false,
            affinity_key: None,
            gateway_proc: "node-1".into(),
        })
        .unwrap();
    assert_eq!(pp.worker_node, n2.node_id);
    assert_eq!(router.cluster().prefill_replicas().count(), 1);
    assert_eq!(
        router.cluster().prefill_replicas().next().unwrap().node_id,
        n2.node_id
    );
    assert_eq!(
        router
            .cluster()
            .decode_replicas_in_tier(&TierId::new("fast"))
            .count(),
        1
    );
    assert_eq!(
        router
            .cluster()
            .decode_replicas_in_tier(&TierId::new("fast"))
            .next()
            .unwrap()
            .node_id,
        n2.node_id
    );

    // 2. All Node 1 regions are marked draining (blocked for new writes), yet cached reads still hit!
    for &rid in &router.cluster().node(n1.node_id).unwrap().region_ids {
        assert!(router.cache().is_region_draining(rid));
    }
    assert_eq!(
        router
            .cache()
            .query_prefix(&domain, &keys, &[], None)
            .usable_pages,
        2
    );

    // 3. Node 1 heartbeat reporting draining=false MUST NOT override admin_draining or Cordoned.
    let hb_res = router.apply_heartbeat(&NodeHeartbeatMsg {
        generation: 0,
        group_usage: Vec::new(),
        node_id: n1.node_id,
        preprocess: None,
        replicas: vec![
            ReplicaLoadReport {
                replica_id: n1.replicas[0].replica_id,
                healthy: true,
                draining: false,
                ..ReplicaLoadReport::default()
            },
            ReplicaLoadReport {
                replica_id: n1.replicas[1].replica_id,
                healthy: true,
                draining: false,
                ..ReplicaLoadReport::default()
            },
        ],
        incarnation: IncarnationId::default(),
        transfer_lanes: Default::default(),
    });
    assert_eq!(hb_res, HeartbeatOutcome::Accepted);
    assert_eq!(
        router.cluster().node(n1.node_id).unwrap().lifecycle,
        NodeLifecycle::Cordoned
    );
    assert!(
        router
            .cluster()
            .replica(n1.replicas[0].replica_id)
            .unwrap()
            .admin_draining
    );
    assert_eq!(router.cluster().prefill_replicas().count(), 1);

    // 4. Uncordon restores Active & all serving roles + region writability.
    router
        .submit_command(n1.node_id, keel_router::NodeCommand::Resume)
        .unwrap();
    let actions = router.take_actions();
    assert!(actions.iter().any(|a| matches!(
        a,
        RouterAction::SetNodeDrain { node_id, msg } if *node_id == n1.node_id && !msg.draining
    )));
    assert_eq!(
        router.cluster().node(n1.node_id).unwrap().lifecycle,
        NodeLifecycle::Active
    );
    assert_eq!(router.cluster().prefill_replicas().count(), 2);
    assert_eq!(
        router
            .cluster()
            .decode_replicas_in_tier(&TierId::new("fast"))
            .count(),
        2
    );
    assert_eq!(router.cluster().preprocess_workers().count(), 2);
    for &rid in &router.cluster().node(n1.node_id).unwrap().region_ids {
        assert!(!router.cache().is_region_draining(rid));
    }
}

#[test]
fn selective_tier_drain_migrates_promoted_and_pinned_pages_and_skips_l3_and_shared() {
    let mut router = Router::new(defaults::default_policy(), RouterConfig::default());
    let caps = test_caps("model-drain", 4);
    let domain = CacheDomain::from_capabilities(&caps);

    // Node 1 has L1 GPU (8 slots), L2 HostLocal (8), L2 HostPool (8), L3 local storage (8), L3 shared storage (8).
    let n1 = router
        .register_node(
            register_req(
                "node-1",
                None,
                vec![
                    host_pool_reg(CacheTier::HostLocal, &domain, 8, StorageScope::Local),
                    host_pool_reg(CacheTier::HostPool, &domain, 8, StorageScope::Local),
                    host_pool_reg(
                        CacheTier::Storage { priority: 0 },
                        &domain,
                        8,
                        StorageScope::Local,
                    ),
                    host_pool_reg(
                        CacheTier::Storage { priority: 1 },
                        &domain,
                        8,
                        StorageScope::Shared,
                    ),
                ],
                vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p1".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![8],
                        exports: Vec::new(),
                    },
                )],
            ),
            None,
            None,
        )
        .unwrap();

    // Node 2 is the surviving node contributing to shared HostPool (16 slots) and L3 Storage(0).
    let n2 = router
        .register_node(
            register_req(
                "node-2",
                None,
                vec![
                    host_pool_reg(CacheTier::HostPool, &domain, 16, StorageScope::Local),
                    host_pool_reg(
                        CacheTier::Storage { priority: 0 },
                        &domain,
                        16,
                        StorageScope::Local,
                    ),
                ],
                vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p2".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![8],
                        exports: Vec::new(),
                    },
                )],
            ),
            None,
            None,
        )
        .unwrap();

    let n1_gpu_pool = n1.replicas[0].workspace().unwrap().workspace_pool;
    let n1_hl_pool = n1.host_pools[0].0;
    let shared_hp_pool = n1.host_pools[1].0;
    let n1_hp_region = n1.host_pools[1].1[0].1;
    let n2_hp_region = n2.host_pools[0].1[0].1;
    assert_eq!(shared_hp_pool, n2.host_pools[0].0);

    // 1. Seed pages into Node 1 L1 GPU, then evict one batch into Node 1 HostLocal, and one into Node 1 HostPool.
    let chain_a = [PageKey(1), PageKey(2)];
    seal_pages_in_pool(&mut router, &domain, n1_gpu_pool, n1.node_id, &chain_a);

    // Evict chain_a from Node 1 GPU -> Node 1 HostLocal.
    let out = router.drive_reclaim_chain(
        keel_router::ReclaimPlan {
            pool: n1_gpu_pool,
            kind: KindId(0),
            target_free: 8,
            max_nodes: 8,
        },
        0,
    );
    assert!(!out.batches.is_empty());
    for a in router.take_actions() {
        if let RouterAction::ReclaimMove { cmd, .. } = a {
            router.on_reclaim_done(ReclaimDoneMsg {
                ticket: cmd.ticket,
                ok: true,
            });
        }
    }

    // Evict chain_a from Node 1 HostLocal -> shared HostPool (pick Node 1 region by temporarily cordoning n2_hp_region).
    router
        .cache_mut()
        .set_region_draining(n2_hp_region, true)
        .unwrap();
    let _ = router.drive_reclaim_chain(
        keel_router::ReclaimPlan {
            pool: n1_hl_pool,
            kind: KindId(0),
            target_free: 8,
            max_nodes: 8,
        },
        0,
    );
    for a in router.take_actions() {
        if let RouterAction::ReclaimMove { cmd, .. } = a {
            assert!(cmd.copies.iter().all(|c| c.dst.region == n1_hp_region));
            router.on_reclaim_done(ReclaimDoneMsg {
                ticket: cmd.ticket,
                ok: true,
            });
        }
    }
    router
        .cache_mut()
        .set_region_draining(n2_hp_region, false)
        .unwrap();

    // 2. Seed chain_b into Node 1 HostLocal.
    let chain_b = [PageKey(10), PageKey(11)];
    seal_pages_in_pool(&mut router, &domain, n1_gpu_pool, n1.node_id, &chain_b);
    let _ = router.drive_reclaim_chain(
        keel_router::ReclaimPlan {
            pool: n1_gpu_pool,
            kind: KindId(0),
            target_free: 8,
            max_nodes: 8,
        },
        0,
    );
    for a in router.take_actions() {
        if let RouterAction::ReclaimMove { cmd, .. } = a {
            router.on_reclaim_done(ReclaimDoneMsg {
                ticket: cmd.ticket,
                ok: true,
            });
        }
    }

    // Seed a prefix on Node 2 HostPool for promotion to the draining node.
    let promoted = [PageKey(20), PageKey(21)];
    seal_pages_in_pool(
        &mut router,
        &domain,
        n2.replicas[0].workspace().unwrap().workspace_pool,
        n2.node_id,
        &promoted,
    );
    router
        .cache_mut()
        .set_region_draining(n1_hp_region, true)
        .unwrap();
    let _ = router.drive_reclaim_chain(
        keel_router::ReclaimPlan {
            pool: n2.replicas[0].workspace().unwrap().workspace_pool,
            kind: KindId(0),
            target_free: 8,
            max_nodes: 8,
        },
        0,
    );
    for a in router.take_actions() {
        if let RouterAction::ReclaimMove { cmd, .. } = a {
            assert!(cmd.copies.iter().all(|c| c.dst.region == n2_hp_region));
            router.on_reclaim_done(ReclaimDoneMsg {
                ticket: cmd.ticket,
                ok: true,
            });
        }
    }
    router
        .cache_mut()
        .set_region_draining(n1_hp_region, false)
        .unwrap();
    // Promote the prefix into Node 1 GPU memory.
    let (cluster, cache) = router.cluster_and_cache_mut();
    let dup_admit = cache
        .admit(
            cluster,
            &AdmitParams {
                domain: &domain,
                workspace: n1_gpu_pool,
                dst_node: n1.node_id,
                keys: &promoted,
                max_use_pages: 2,
                need_boundary: &[],
                total_pages: 2,
                private_slots: &[],
                snapshots: None,
                accounted_pages: 0,
            },
            |_, cands| cands.first().map(|c| c.slot),
        )
        .unwrap();
    if let Some(t) = dup_admit.load_ticket {
        cache.finish_load(t, true).unwrap();
    }
    cache.release(dup_admit.lease).unwrap();

    // 3. Submit an active Prefill job on Node 1 that has 1 pre-existing sealed L1 page (PageKey(30))
    //    AND 1 new unsealed page (PageKey(31)) still in Slot::Lease while drain starts!
    seal_pages_in_pool(
        &mut router,
        &domain,
        n1_gpu_pool,
        n1.node_id,
        &[PageKey(30)],
    );
    // Temporarily cordon Node 2 so the job lands deterministically on Node 1.
    router
        .submit_command(n2.node_id, keel_router::NodeCommand::Cordon)
        .unwrap();
    let _ = router.take_actions();
    let job = make_job(50, "model-drain", vec![1u32; 32], vec![30, 31]);
    assert!(router.submit_job(job).accepted);
    router.step();
    let active_lease = router
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::RunPrefill { node_id, cmd } if node_id == n1.node_id => Some(cmd.lease),
            _ => None,
        })
        .expect("job dispatched to Node 1");
    router
        .submit_command(n2.node_id, keel_router::NodeCommand::Resume)
        .unwrap();
    let _ = router.take_actions();

    // 4. Start selective-tier drain with max_tier = Some(HostPool) and stop_workload = true.
    router
        .submit_command(
            n1.node_id,
            keel_router::NodeCommand::Drain(keel_router::DrainSpec {
                migration: Some(KvMigrationSpec {
                    max_tier: Some(CacheTier::HostPool),
                    target_policy: MigrationTargetPolicy::AutoFallback,
                    skip_shared_storage: true,
                    max_in_flight_batches: 4,
                    max_slots_per_batch: 64,
                    ..Default::default()
                }),
                timeout_ms: Some(Duration::from_secs(60)).map(|v| v.as_millis() as u64),
                ..Default::default()
            }),
        )
        .unwrap();

    let progress = router.kv_migration_progress(n1.node_id).unwrap();
    // Only L1 GPU, L2 HostLocal, and L2 HostPool (3 regions) are in scope; both L3 storage regions are skipped.
    assert_eq!(progress.regions_total, 3);
    assert_eq!(
        progress.dropped_dedup, 0,
        "promoted pages need a fresh transfer"
    );
    assert!(
        progress.skipped_pinned >= 1,
        "active Slot::Lease must be counted as skipped_pinned"
    );

    // Pump all ReclaimMove batches produced during initial pass (while request 50 is still active!).
    let mut moved_regions = Vec::new();
    for _ in 0..8 {
        let mut saw_move = false;
        for a in router.take_actions() {
            if let RouterAction::ReclaimMove { node_id, cmd } = a {
                assert_eq!(
                    node_id, n1.node_id,
                    "Source-Push must execute on draining node"
                );
                for c in &cmd.copies {
                    assert_eq!(
                        c.dst.region, n2_hp_region,
                        "all copies must land on Node 2 HostPool"
                    );
                    moved_regions.push(c.src.region);
                }
                router.on_reclaim_done(ReclaimDoneMsg {
                    ticket: cmd.ticket,
                    ok: true,
                });
                saw_move = true;
            }
        }
        if !saw_move {
            break;
        }
    }

    // Node 1 MUST still be Draining because request 50 is still active!
    assert_eq!(
        router.cluster().node(n1.node_id).unwrap().lifecycle,
        NodeLifecycle::Draining
    );

    // 5. Request 50 seals its new page (PageKey(31)) and finishes its lease.
    router.on_seal_pages(keel_router::wire::SealPagesMsg {
        lease: active_lease,
        pages: vec![(PageKey(31), Vec::new())],
    });
    router.on_finish_lease(FinishLeaseMsg {
        output_keys: Vec::new(),
        outputs: 0,
        req_id: ReqId(50),
        lease: active_lease,
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    router.step();

    // Final cleanup moves newly sealed PageKey(31) after PageKey(30)'s reader has exited.
    let mut saw_final_move = false;
    let mut saw_region_failed = false;
    let mut saw_stop_workload = false;
    for _ in 0..6 {
        for a in router.take_actions() {
            match a {
                RouterAction::ReclaimMove { node_id, cmd } => {
                    assert_eq!(node_id, n1.node_id);
                    saw_final_move = true;
                    router.on_reclaim_done(ReclaimDoneMsg {
                        ticket: cmd.ticket,
                        ok: true,
                    });
                }
                RouterAction::RegionFailed { node_id, msg } if node_id == n2.node_id => {
                    assert_eq!(msg.dead_node, n1.node_id);
                    saw_region_failed = true;
                }
                RouterAction::StopWorkload { node_id, .. } if node_id == n1.node_id => {
                    saw_stop_workload = true;
                }
                _ => {}
            }
        }
        router.step();
    }

    assert!(
        saw_final_move,
        "newly sealed page from completed lease must migrate in final pass"
    );
    assert!(
        saw_region_failed,
        "drain completion must broadcast RegionFailed to surviving nodes"
    );
    assert!(saw_stop_workload, "drain completion must emit StopWorkload");
    assert_eq!(
        router.cluster().node(n1.node_id).unwrap().lifecycle,
        NodeLifecycle::Stopped
    );

    // Verify ALL migrated chains survive intact on Node 2 even after Node 1's regions are failed!
    assert_eq!(
        router
            .cache()
            .query_prefix(&domain, &chain_a, &[], None)
            .usable_pages,
        2
    );
    assert_eq!(
        router
            .cache()
            .query_prefix(&domain, &chain_b, &[], None)
            .usable_pages,
        2
    );
    assert_eq!(
        router
            .cache()
            .query_prefix(&domain, &promoted, &[], None)
            .usable_pages,
        2
    );
    assert_eq!(
        router
            .cache()
            .query_prefix(&domain, &[PageKey(30), PageKey(31)], &[], None)
            .usable_pages,
        2
    );
}

#[test]
fn migration_target_policy_explicit_tier_and_auto_fallback_blocked_reclaim() {
    let mut router = Router::new(defaults::default_policy(), RouterConfig::default());
    let caps = test_caps("model-mig", 4);
    let domain = CacheDomain::from_capabilities(&caps);

    // Node 1: GPU (4 slots).
    let n1 = router
        .register_node(
            register_req(
                "node-1",
                None,
                Vec::new(),
                vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p1".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![4],
                        exports: Vec::new(),
                    },
                )],
            ),
            None,
            None,
        )
        .unwrap();

    // Node 2: small HostPool (2 slots) chained to Storage(0) (8 slots).
    let n2 = router
        .register_node(
            register_req(
                "node-2",
                None,
                vec![
                    host_pool_reg(CacheTier::HostPool, &domain, 2, StorageScope::Local),
                    host_pool_reg(
                        CacheTier::Storage { priority: 0 },
                        &domain,
                        8,
                        StorageScope::Local,
                    ),
                ],
                vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p2".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![4],
                        exports: Vec::new(),
                    },
                )],
            ),
            None,
            None,
        )
        .unwrap();

    let n2_hp_region = n2.host_pools[0].1[0].1;
    let n2_st_region = n2.host_pools[1].1[0].1;

    // 1. Test ExplicitTier to a non-existent tier -> skipped_no_target without crashing or looping.
    seal_pages_in_pool(
        &mut router,
        &domain,
        n1.replicas[0].workspace().unwrap().workspace_pool,
        n1.node_id,
        &[PageKey(500), PageKey(501)],
    );
    let prog_miss = router
        .start_kv_migration(
            n1.node_id,
            KvMigrationSpec {
                max_tier: Some(CacheTier::GpuWorkspace),
                target_policy: MigrationTargetPolicy::ExplicitTier(CacheTier::Storage {
                    priority: 9,
                }),
                skip_shared_storage: true,
                max_in_flight_batches: 4,
                max_slots_per_batch: 64,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(prog_miss.skipped_no_target, 1);
    assert!(!prog_miss.active);

    // Explicit migration during a graceful drain must not detach a populated
    // source simply because the last scan found no eligible destination.
    let unavailable = KvMigrationSpec {
        max_tier: Some(CacheTier::GpuWorkspace),
        target_policy: MigrationTargetPolicy::ExplicitTier(CacheTier::Storage { priority: 9 }),
        ..KvMigrationSpec::default()
    };
    router
        .submit_command(
            n1.node_id,
            keel_router::NodeCommand::Drain(keel_router::DrainSpec {
                migration: Some(unavailable),
                timeout_ms: Some(Duration::ZERO).map(|v| v.as_millis() as u64),
                ..Default::default()
            }),
        )
        .unwrap();
    router.step();
    assert_eq!(
        router.cluster().node(n1.node_id).unwrap().lifecycle,
        NodeLifecycle::Draining
    );
    assert!(
        router
            .submit_command(n1.node_id, keel_router::NodeCommand::Start(None))
            .is_err()
    );
    router
        .submit_command(n1.node_id, keel_router::NodeCommand::Resume)
        .unwrap();
    let available = KvMigrationSpec {
        max_tier: Some(CacheTier::GpuWorkspace),
        target_policy: MigrationTargetPolicy::ExplicitTier(CacheTier::Storage { priority: 0 }),
        ..KvMigrationSpec::default()
    };
    router
        .submit_command(
            n1.node_id,
            keel_router::NodeCommand::Drain(keel_router::DrainSpec {
                migration: Some(available),
                timeout_ms: Some(Duration::ZERO).map(|v| v.as_millis() as u64),
                ..Default::default()
            }),
        )
        .unwrap();
    let ticket = router
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::ReclaimMove { cmd, .. } => Some(cmd.ticket),
            _ => None,
        })
        .expect("evacuation started");
    router.on_reclaim_done(ReclaimDoneMsg { ticket, ok: false });
    router.step();
    assert_eq!(
        router.cluster().node(n1.node_id).unwrap().lifecycle,
        NodeLifecycle::Draining
    );
    assert_eq!(
        router
            .kv_migration_progress(n1.node_id)
            .unwrap()
            .moves_failed,
        2
    );
    router
        .submit_command(n1.node_id, keel_router::NodeCommand::Resume)
        .unwrap();

    // 2. Test ExplicitTier(Storage(0)) moves directly into Storage(0) even though HostPool is free.
    let _ = router.take_actions();
    router
        .start_kv_migration(
            n1.node_id,
            KvMigrationSpec {
                max_tier: Some(CacheTier::GpuWorkspace),
                target_policy: MigrationTargetPolicy::ExplicitTier(CacheTier::Storage {
                    priority: 0,
                }),
                skip_shared_storage: true,
                max_in_flight_batches: 4,
                max_slots_per_batch: 64,
                ..Default::default()
            },
        )
        .unwrap();
    let mut moved_to_storage = 0usize;
    for a in router.take_actions() {
        if let RouterAction::ReclaimMove { cmd, .. } = a {
            for c in &cmd.copies {
                assert_eq!(c.dst.region, n2_st_region);
                moved_to_storage += 1;
            }
            router.on_reclaim_done(ReclaimDoneMsg {
                ticket: cmd.ticket,
                ok: true,
            });
        }
    }
    assert_eq!(moved_to_storage, 2);
    // Cancel restores region writability on Active node 1.
    let _ = router.cancel_kv_migration(n1.node_id);
    // Explicitly un-drain n1 gpu region so we can seal new pages for the AutoFallback full-target test.
    let n1_gpu_rid = n1.replicas[0].workspace().unwrap().workspace_regions[0];
    router
        .cache_mut()
        .set_region_draining(n1_gpu_rid, false)
        .unwrap();
    router
        .cluster_mut()
        .region_mut(n1_gpu_rid)
        .unwrap()
        .draining = false;

    // 3. Fill Node 2's HostPool completely (2/2 slots) so AutoFallback hits blocked=Some(HostPool)
    //    and triggers cascading reclaim from HostPool -> Storage(0), then resumes migration!
    seal_pages_in_pool(
        &mut router,
        &domain,
        n2.replicas[0].workspace().unwrap().workspace_pool,
        n2.node_id,
        &[PageKey(600), PageKey(601)],
    );
    let _ = router.drive_reclaim_chain(
        keel_router::ReclaimPlan {
            pool: n2.replicas[0].workspace().unwrap().workspace_pool,
            kind: KindId(0),
            target_free: 4,
            max_nodes: 4,
        },
        0,
    );
    for a in router.take_actions() {
        if let RouterAction::ReclaimMove { cmd, .. } = a {
            assert!(cmd.copies.iter().all(|c| c.dst.region == n2_hp_region));
            router.on_reclaim_done(ReclaimDoneMsg {
                ticket: cmd.ticket,
                ok: true,
            });
        }
    }
    assert_eq!(
        router.cache().pool_available_min(n2.host_pools[0].0),
        Some(0)
    );

    // Seed 2 fresh pages on Node 1 GPU and drain with AutoFallback.
    seal_pages_in_pool(
        &mut router,
        &domain,
        n1.replicas[0].workspace().unwrap().workspace_pool,
        n1.node_id,
        &[PageKey(700), PageKey(701)],
    );
    router
        .submit_command(
            n1.node_id,
            keel_router::NodeCommand::Drain(keel_router::DrainSpec {
                migration: Some(KvMigrationSpec {
                    max_tier: Some(CacheTier::GpuWorkspace),
                    target_policy: MigrationTargetPolicy::AutoFallback,
                    skip_shared_storage: true,
                    max_in_flight_batches: 4,
                    max_slots_per_batch: 64,
                    ..Default::default()
                }),
                timeout_ms: Some(Duration::from_secs(60)).map(|v| v.as_millis() as u64),
                ..Default::default()
            }),
        )
        .unwrap();

    // First action must be Node 2 reclaiming HostPool -> Storage(0) to make room!
    let mut saw_n2_reclaim = false;
    let mut saw_n1_evac_to_hp = false;
    for _ in 0..6 {
        for a in router.take_actions() {
            if let RouterAction::ReclaimMove { node_id, cmd } = a {
                if node_id == n2.node_id && cmd.copies.iter().all(|c| c.dst.region == n2_st_region)
                {
                    saw_n2_reclaim = true;
                }
                if node_id == n1.node_id && cmd.copies.iter().all(|c| c.dst.region == n2_hp_region)
                {
                    saw_n1_evac_to_hp = true;
                }
                router.on_reclaim_done(ReclaimDoneMsg {
                    ticket: cmd.ticket,
                    ok: true,
                });
            }
        }
        router.step();
    }
    assert!(
        saw_n2_reclaim,
        "full target HostPool must trigger downstream reclaim to Storage(0)"
    );
    assert!(
        saw_n1_evac_to_hp,
        "migration must resume into freed HostPool slots after reclaim"
    );
    assert_eq!(
        router.cluster().node(n1.node_id).unwrap().lifecycle,
        NodeLifecycle::Stopped
    );
    assert_eq!(
        router
            .cache()
            .query_prefix(&domain, &[PageKey(700), PageKey(701)], &[], None)
            .usable_pages,
        2
    );
    assert_eq!(
        router
            .cache()
            .query_prefix(&domain, &[PageKey(600), PageKey(601)], &[], None)
            .usable_pages,
        2
    );
}

#[test]
fn prefill_crash_transparent_retry_across_prefilling_bound_and_decode_queue() {
    // Part A: Prefilling & DecodeQueue transparent retry when a surviving P exists.
    let mut policy = defaults::default_policy();
    policy.handoff_lead = defaults::LeadStepHandoffPolicy::post_prefill();
    let router = Router::new(
        policy,
        RouterConfig {
            max_prefill_retries: 1,
            ..RouterConfig::default()
        },
    );
    struct Count(std::sync::Arc<std::sync::atomic::AtomicU32>);
    impl keel_router::UsagePolicy for Count {
        fn observe(&mut self, _: &PreprocessedJob) -> keel_router::UsageObservation {
            self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Default::default()
        }
        fn cached_tokens(
            &self,
            _: &PreprocessedJob,
            facts: keel_router::DispatchFacts,
            _: keel_router::UsageObservation,
        ) -> u32 {
            facts.physical_tokens
        }
        fn finish(&mut self, _: ReqId, keys: Option<&[PageKey]>) {
            assert!(keys.is_none());
            self.0.fetch_add(10, std::sync::atomic::Ordering::Relaxed);
        }
    }
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
    let mut router = router.with_usage_policy(Count(calls.clone()));
    let caps = test_caps("model-retry", 4);

    let p1 = router
        .register_node(
            register_req(
                "p-node-1",
                None,
                Vec::new(),
                vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p1".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![8],
                        exports: Vec::new(),
                    },
                )],
            ),
            None,
            None,
        )
        .unwrap();
    let p2 = router
        .register_node(
            register_req(
                "p-node-2",
                None,
                Vec::new(),
                vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p2".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![8],
                        exports: Vec::new(),
                    },
                )],
            ),
            None,
            None,
        )
        .unwrap();

    // Job 1 dispatched to P1 -> kill P1 -> must retry on P2 without JobFailed!
    assert!(
        router
            .submit_job(make_job(1, "model-retry", vec![1u32; 16], vec![1]))
            .accepted
    );
    router.step();
    let first_p = router
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::RunPrefill { node_id, .. } => Some(node_id),
            _ => None,
        })
        .unwrap();
    assert_eq!(first_p, p1.node_id);

    router.on_node_down(p1.node_id);
    let down_actions = router.take_actions();
    assert!(
        !down_actions
            .iter()
            .any(|a| matches!(a, RouterAction::JobFailed { .. })),
        "first Prefill crash with surviving P must transparently retry instead of JobFailed"
    );
    assert_eq!(router.prefill_queue_len(), 1);

    router.step();
    let retry_p = router
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::RunPrefill { node_id, cmd } if cmd.job.req_id == ReqId(1) => {
                Some(node_id)
            }
            _ => None,
        })
        .expect("retried job must dispatch to surviving P2");
    assert_eq!(retry_p, p2.node_id);

    // Killing P2 too exhausts retries (and no P left) -> emits JobFailed.
    router.on_node_down(p2.node_id);
    assert!(
        router
            .take_actions()
            .iter()
            .any(|a| matches!(a, RouterAction::JobFailed { msg, .. } if msg.req_id == ReqId(1)))
    );

    assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 11);
    let status = router.admin_cluster_status();
    let g = &status.cache_usage[0];
    assert_eq!(
        (g.admitted, g.retries, g.observations, g.commits),
        (1, 1, 1, 1)
    );
    assert_eq!(
        (g.inflight, g.failed, g.cancelled, g.prompt_tokens),
        (0, 1, 0, 0)
    );

    // Part B: PrefillingBound P crash -> cancels D, parks D lease in orphaned_leases, retries on P2!
    let mut router_b = Router::new(
        defaults::default_policy(),
        RouterConfig {
            max_prefill_retries: 1,
            ..RouterConfig::default()
        },
    );
    let pb1 = router_b
        .register_node(
            register_req(
                "pb-1",
                None,
                Vec::new(),
                vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p1".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![8],
                        exports: Vec::new(),
                    },
                )],
            ),
            None,
            None,
        )
        .unwrap();
    let pb2 = router_b
        .register_node(
            register_req(
                "pb-2",
                None,
                Vec::new(),
                vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p2".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![8],
                        exports: Vec::new(),
                    },
                )],
            ),
            None,
            None,
        )
        .unwrap();
    let d1 = router_b
        .register_node(
            register_req(
                "d-1",
                None,
                Vec::new(),
                vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("fast")),
                        ep_name: "d1".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![16],
                        exports: Vec::new(),
                    },
                )],
            ),
            None,
            None,
        )
        .unwrap();

    // The worker is about to run its last prompt chunk.
    assert!(
        router_b
            .submit_job(make_job(2, "model-retry", vec![1u32; 16], vec![2]))
            .accepted
    );
    router_b.step();
    let mut actions = router_b.take_actions();
    let RouterAction::RunPrefill { cmd, .. } = &actions[0] else {
        panic!("expected Prefill")
    };
    router_b.on_prefill_lead_trigger(keel_router::wire::PrefillLeadTriggerMsg {
        prefill_lease: cmd.lease,
        req_id: cmd.job.req_id,
        replica_id: cmd.replica_id,
        computed_tokens: 0,
        remaining_tokens: 16,
        ready_full_pages: 0,
        remaining_steps_est: 1,
    });
    actions.extend(router_b.take_actions());
    let d_lease = actions
        .iter()
        .find_map(|a| match a {
            RouterAction::PrepareDecode { cmd, .. } => Some(cmd.lease),
            _ => None,
        })
        .expect("short prompt must bind Decode");

    // Kill PB1 -> D gets CancelOnNode, NO JobFailed, req 2 re-queued & dispatched to PB2!
    router_b.on_node_down(pb1.node_id);
    let down_b = router_b.take_actions();
    assert!(down_b.iter().any(|a| matches!(
        a,
        RouterAction::CancelOnNode { node_id, msg } if *node_id == d1.node_id && msg.req_id == ReqId(2)
    )));
    assert!(
        !down_b
            .iter()
            .any(|a| matches!(a, RouterAction::JobFailed { .. }))
    );

    // The decoder's acknowledgement and the independent producer fence
    // must both arrive before the orphan's workspace can be reused.
    router_b.step();
    assert!(
        !router_b
            .take_actions()
            .iter()
            .any(|a| matches!(a, RouterAction::RunPrefill { .. }))
    );
    router_b.on_preparation_cancelled(ReqId(2), d_lease);
    assert_eq!(router_b.unfenced_operations(pb1.node_id), 1);
    assert!(router_b.confirm_io_stopped(router_b.fence_target(pb1.node_id).unwrap()));
    assert_eq!(
        router_b
            .cache()
            .pool_available_min(d1.replicas[0].workspace().unwrap().workspace_pool),
        Some(16)
    );

    router_b.step();
    let retry_actions = router_b.take_actions();
    assert!(retry_actions.iter().any(|a| matches!(
        a,
        RouterAction::RunPrefill { node_id, cmd } if *node_id == pb2.node_id && cmd.job.req_id == ReqId(2)
    )));

    // Part C: DecodeQueue P crash (no Decode replica yet) -> transparently retries on surviving P2!
    let mut policy_c = defaults::default_policy();
    policy_c.handoff_lead = defaults::LeadStepHandoffPolicy::post_prefill();
    let mut router_c = Router::new(
        policy_c,
        RouterConfig {
            max_prefill_retries: 1,
            ..RouterConfig::default()
        },
    );
    let pc1 = router_c
        .register_node(
            register_req(
                "pc-1",
                None,
                Vec::new(),
                vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p1".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![8],
                        exports: Vec::new(),
                    },
                )],
            ),
            None,
            None,
        )
        .unwrap();
    let pc2 = router_c
        .register_node(
            register_req(
                "pc-2",
                None,
                Vec::new(),
                vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p2".into(),
                        capabilities: caps,
                        slots_per_kind: vec![8],
                        exports: Vec::new(),
                    },
                )],
            ),
            None,
            None,
        )
        .unwrap();
    assert!(
        router_c
            .submit_job(make_job(3, "model-retry", vec![1u32; 16], vec![3]))
            .accepted
    );
    router_c.step();
    let p_lease = router_c
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } => Some(cmd.lease),
            _ => None,
        })
        .unwrap();
    router_c.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: ReqId(3),
            prefill_node: pc1.node_id,
            prefill_replica: pc1.replicas[0].replica_id,
            prefill_lease: p_lease,
            first_token: 42,
            first_token_logprob: None,
            sealed_pages: 1,
            tail_pages: vec![(
                KindId(0),
                keel_router::SlotRef {
                    span: None,
                    region: RegionId(1),
                    index: 0,
                },
            )],
            state_slots: Vec::new(),
            prompt_usage: PromptUsage::default(),
        },
        sealed: vec![(PageKey(3), Vec::new())],
        error: None,
    });
    assert_eq!(router_c.decode_queue_len(), 1);

    router_c.on_node_down(pc1.node_id);
    assert_eq!(router_c.decode_queue_len(), 0);
    assert_eq!(router_c.prefill_queue_len(), 1);
    assert!(
        !router_c
            .take_actions()
            .iter()
            .any(|a| matches!(a, RouterAction::JobFailed { .. }))
    );
    router_c.step();
    assert!(router_c.take_actions().iter().any(|a| matches!(
        a,
        RouterAction::RunPrefill { node_id, cmd } if *node_id == pc2.node_id && cmd.job.req_id == ReqId(3)
    )));
}

#[test]
fn router_endpoint_admin_rpcs_chunk_drain_and_incarnation_fencing_over_keel_link() {
    let link = Link::new(LinkConfig {
        name: "cluster-ctrl".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let mut node_ep = link.endpoint("node-ctrl", EndpointOpts::default()).unwrap();
    let mut peer_pp_ep = link.endpoint("pp-peer", EndpointOpts::default()).unwrap();
    let mut admin_ep = link.endpoint("admin", EndpointOpts::default()).unwrap();

    let mut endpoint = RouterEndpoint::new(
        Router::new(defaults::default_policy(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );

    // 1. Managed NODE_HELLO + REGISTER_NODE over keel-link.
    let mut inventory = sample_inventory(0);
    inventory
        .extensions
        .insert("example.mode".into(), "local".into());
    let hello_call = node_ep
        .call(
            router_addr,
            &NODE_HELLO,
            NodeHelloReq {
                await_controller: false,
                node_name: "managed-1".into(),
                proc_name: "cluster-ctrl".into(),
                control_ep: "node-ctrl".into(),
                link_addr: None,
                transport_peer_addr: "127.0.0.1:9100".into(),
                incarnation: IncarnationId(42),
                labels: BTreeMap::new(),
                role_hint: Some("host".into()),
                inventory: inventory.clone(),
            },
            CallOpts::default(),
        )
        .unwrap();
    endpoint.poll();
    let hello_reply = match node_ep.poll().unwrap() {
        Incoming::Reply { call, result } => {
            assert_eq!(call, hello_call);
            result.unwrap().take(&NODE_HELLO).unwrap()
        }
        other => panic!("expected NODE_HELLO reply, got {other:?}"),
    };
    assert_eq!(hello_reply.lifecycle, NodeLifecycle::Stopped);
    let registered = endpoint
        .router()
        .cluster()
        .node(hello_reply.node_id)
        .unwrap();
    assert_eq!(registered.inventory.as_ref(), Some(&inventory));

    macro_rules! manage {
        ($method:expr,$suffix:expr,$body:expr) => {{
            let cmd = ManagementReq {
                method: $method.into(),
                path: format!("/admin/v1/nodes/managed-1{}", $suffix),
                body: $body.into(),
            };
            let sent = admin_ep
                .call(router_addr, &MANAGEMENT, cmd, CallOpts::default())
                .unwrap();
            endpoint.poll();
            let Incoming::Reply { call, result } = admin_ep.poll().unwrap() else {
                panic!("management reply")
            };
            assert_eq!(sent, call);
            let response = result.unwrap().take(&MANAGEMENT).unwrap();
            assert_eq!(response.status, 202, "{}", response.body);
            serde_json::from_str::<serde_json::Value>(&response.body).unwrap()
        }};
    }
    let assignment = serde_json::json!({"assignment":NodeAssignment::default()});
    assert_eq!(
        manage!("POST", "/start-workload", assignment.to_string())["phase"],
        "Starting"
    );
    // Drain AssignNodeSpec message on node_ep.
    assert!(node_ep.poll().is_some());

    // Register node with matching incarnation -> Active.
    let reg_call = node_ep
        .call(
            router_addr,
            &REGISTER_NODE,
            RegisterNodeReq {
                node_id: Some(hello_reply.node_id),
                incarnation: IncarnationId(42),
                assignment_generation: 1,
                control_ep: "node-ctrl".into(),
                ..register_req(
                    "cluster-ctrl",
                    Some(PreprocessWorkerInfo {
                        ep_name: "node-ctrl".into(),
                        models: vec!["m".into()],
                        cpu_cores: 8,
                        stash_capacity_bytes: 1 << 20,
                    }),
                    Vec::new(),
                    Vec::new(),
                )
            },
            CallOpts::default(),
        )
        .unwrap();
    endpoint.poll();
    let _ = node_ep.poll().unwrap();
    let _ = reg_call;

    // Enroll the two controllers, then observe cordon through an authoritative snapshot.
    let registration = |name: &str, ep: &str| ChunkRegisterReq {
        arena_epoch: 1,
        peer: ChunkPeerWire {
            proc_name: name.into(),
            ep_name: ep.into(),
            link_addr: None,
            fabric_addr: format!("loopback:{name}"),
            arena_desc: vec![1],
            capacity_bytes: 1 << 20,
            free_bytes: 1 << 20,
        },
    };
    node_ep
        .call(
            router_addr,
            &CHUNK_REGISTER,
            registration("cluster-ctrl", "node-ctrl"),
            CallOpts::default(),
        )
        .unwrap();
    peer_pp_ep
        .call(
            router_addr,
            &CHUNK_REGISTER,
            registration("peer-pp", "pp-peer"),
            CallOpts::default(),
        )
        .unwrap();
    endpoint.poll();
    let mut peer_id = None;
    while let Some(ev) = peer_pp_ep.poll() {
        if let Incoming::Reply { result, .. } = ev {
            peer_id = Some(result.unwrap().take(&CHUNK_REGISTER).unwrap().identity);
        }
    }
    while node_ep.poll().is_some() {}

    assert_eq!(manage!("POST", "/cordon", "{}")["state"], "Succeeded");
    peer_pp_ep
        .call(
            router_addr,
            &CHUNK_SNAPSHOT,
            ChunkSnapshotReq {
                identity: peer_id.unwrap(),
                ..Default::default()
            },
            CallOpts::default(),
        )
        .unwrap();
    endpoint.poll();
    let mut saw_cordon = false;
    while let Some(ev) = peer_pp_ep.poll() {
        if let Incoming::Reply { result, .. } = ev {
            let snap = result.unwrap().take(&CHUNK_SNAPSHOT).unwrap();
            saw_cordon = snap.peers.iter().any(|w| {
                w.peer.proc_name == "cluster-ctrl"
                    && w.mode == ChunkMode::Cordoned
                    && !w.capacity.accepting_spill
                    && w.peer.free_bytes == 0
            });
        }
    }
    assert!(saw_cordon);
    while node_ep.poll().is_some() {}

    // 4. Stale heartbeat with mismatched IncarnationId triggers FENCE_NODE back to sender!
    node_ep
        .send(
            router_addr,
            &NODE_HEARTBEAT,
            NodeHeartbeatMsg {
                generation: 1,
                group_usage: Vec::new(),
                node_id: hello_reply.node_id,
                preprocess: None,
                replicas: Vec::new(),
                incarnation: IncarnationId(7),
                transfer_lanes: Default::default(),
            },
            SendOpts::default(),
        )
        .unwrap();
    endpoint.poll();
    let mut saw_fence = false;
    while let Some(ev) = node_ep.poll() {
        if let Incoming::Message(env) = ev
            && env.method() == FENCE_NODE.id()
            && let Ok(fence) = env.take(&FENCE_NODE)
        {
            assert_eq!(fence.node_id, hello_reply.node_id);
            assert_eq!(fence.incarnation, IncarnationId(7));
            saw_fence = true;
        }
    }
    assert!(
        saw_fence,
        "mismatched incarnation heartbeat must emit FENCE_NODE"
    );

    // 5. ADMIN_CLUSTER_STATUS reports node metadata accurately, then disable + deregister.
    let status_call = admin_ep
        .call(
            router_addr,
            &ADMIN_CLUSTER_STATUS,
            AdminClusterStatusReq {},
            CallOpts::default(),
        )
        .unwrap();
    endpoint.poll();
    let status = match admin_ep.poll().unwrap() {
        Incoming::Reply { call, result } => {
            assert_eq!(call, status_call);
            result.unwrap().take(&ADMIN_CLUSTER_STATUS).unwrap()
        }
        other => panic!("expected ADMIN_CLUSTER_STATUS reply, got {other:?}"),
    };
    assert_eq!(status.nodes.len(), 1);
    assert_eq!(status.nodes[0].name, "managed-1");
    assert_eq!(status.nodes[0].lifecycle, NodeLifecycle::Cordoned);
    assert!(status.nodes[0].preprocess_draining);

    let op = manage!("DELETE", "", r#"{"cache":"discard"}"#);
    assert_eq!(op["phase"], "PreparingStop");
    let barrier = std::iter::from_fn(|| node_ep.poll())
        .find_map(|ev| {
            if let Incoming::Message(m) = ev {
                m.take(&keel_router::wire::PREPARE_STOP).ok()
            } else {
                None
            }
        })
        .unwrap();
    node_ep
        .send(
            router_addr,
            &keel_router::wire::STOP_READY,
            barrier,
            SendOpts::default(),
        )
        .unwrap();
    endpoint.poll();
    assert_eq!(
        endpoint
            .router()
            .cluster()
            .node(hello_reply.node_id)
            .unwrap()
            .lifecycle,
        NodeLifecycle::Stopping
    );
    node_ep
        .send(
            router_addr,
            &keel_router::wire::WORKLOAD_STOPPED,
            keel_router::wire::WorkloadStoppedMsg {
                node_id: hello_reply.node_id,
                incarnation: hello_reply.incarnation,
                generation: 1,
            },
            SendOpts::default(),
        )
        .unwrap();
    endpoint.poll();
    assert_eq!(endpoint.router().cluster().all_nodes().count(), 0);
}

#[test]
fn skip_shared_storage_migrates_local_storage_but_skips_shared_cfs() {
    let mut router = Router::new(defaults::default_policy(), RouterConfig::default());
    let caps = test_caps("model-scope", 4);
    let domain = CacheDomain::from_capabilities(&caps);

    let n1 = router
        .register_node(
            register_req(
                "node-1",
                None,
                vec![
                    host_pool_reg(
                        CacheTier::Storage { priority: 0 },
                        &domain,
                        8,
                        StorageScope::Local,
                    ),
                    host_pool_reg(
                        CacheTier::Storage { priority: 1 },
                        &domain,
                        8,
                        StorageScope::Shared,
                    ),
                ],
                Vec::new(),
            ),
            None,
            None,
        )
        .unwrap();
    let _n2 = router
        .register_node(
            register_req(
                "node-2",
                None,
                vec![host_pool_reg(
                    CacheTier::Storage { priority: 0 },
                    &domain,
                    8,
                    StorageScope::Local,
                )],
                Vec::new(),
            ),
            None,
            None,
        )
        .unwrap();

    // Even with max_tier = Storage(1), skip_shared_storage = true includes only local Storage(0) (1 region).
    let prog = router
        .start_kv_migration(
            n1.node_id,
            KvMigrationSpec {
                max_tier: Some(CacheTier::Storage { priority: 1 }),
                target_policy: MigrationTargetPolicy::AutoFallback,
                skip_shared_storage: true,
                max_in_flight_batches: 4,
                max_slots_per_batch: 64,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(prog.regions_total, 1);

    // With skip_shared_storage = false, both Storage(0) and Storage(1) are included (2 regions).
    let prog_all = router
        .start_kv_migration(
            n1.node_id,
            KvMigrationSpec {
                max_tier: Some(CacheTier::Storage { priority: 1 }),
                target_policy: MigrationTargetPolicy::AutoFallback,
                skip_shared_storage: false,
                max_in_flight_batches: 4,
                max_slots_per_batch: 64,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(prog_all.regions_total, 2);
}

#[path = "control_plane/execution.rs"]
mod execution;

#[test]
fn tuned_discard_reaches_both_admin_snapshots() {
    use keel_router::wire::ADMIN_CLUSTER_SUMMARY;
    let mut router = Router::new(defaults::default_policy(), RouterConfig::default());
    let domain = CacheDomain {
        cache_compat: 7,
        page_tokens: 4,
        kinds: vec![("kv".into(), keel_engine_protocol::Coverage::EveryPage)],
    };
    let (host, _) = router
        .cache_mut()
        .add_host_pool(&domain, &[(KindId(0), 1)], None)
        .unwrap();
    let (pool, _) = router
        .cache_mut()
        .add_workspace(&domain, &[1], Some(host))
        .unwrap();
    seal_pages_in_pool(&mut router, &domain, pool, NodeId(1), &[PageKey(42)]);
    let mut config = router.config().clone();
    config.eviction = keel_router::EvictionFactory::idle(Duration::from_secs(3600));
    router.tune_limits(config.clone());
    config.eviction = keel_router::EvictionFactory::idle(Duration::from_nanos(1));
    router.tune_limits(config);
    assert!(router.cache().has_page(&domain, PageKey(42)));
    let result = router.drive_reclaim_chain(
        keel_router::ReclaimPlan {
            pool,
            kind: KindId(0),
            target_free: 1,
            max_nodes: 1,
        },
        0,
    );
    assert_eq!(result.freed, 1);
    assert!(result.batches.is_empty());
    router.tune_limits(RouterConfig::default());

    let link = Link::new(LinkConfig {
        name: "eviction-admin".into(),
        ..Default::default()
    })
    .unwrap();
    let ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let addr = ep.addr();
    let mut admin = link.endpoint("admin", EndpointOpts::default()).unwrap();
    let mut endpoint = RouterEndpoint::new(router, link.clone(), ep);
    for summary in [false, true] {
        let call = if summary {
            admin
                .call(
                    addr,
                    &ADMIN_CLUSTER_SUMMARY,
                    AdminClusterStatusReq {},
                    CallOpts::default(),
                )
                .unwrap()
        } else {
            admin
                .call(
                    addr,
                    &ADMIN_CLUSTER_STATUS,
                    AdminClusterStatusReq {},
                    CallOpts::default(),
                )
                .unwrap()
        };
        endpoint.poll();
        let Incoming::Reply {
            call: received,
            result,
        } = admin.poll().unwrap()
        else {
            panic!()
        };
        assert_eq!(call, received);
        let snapshot = if summary {
            result.unwrap().take(&ADMIN_CLUSTER_SUMMARY).unwrap().status
        } else {
            result.unwrap().take(&ADMIN_CLUSTER_STATUS).unwrap()
        };
        let row = snapshot
            .cache_pools
            .iter()
            .find(|row| row.pool == pool)
            .unwrap();
        assert_eq!(row.reclaim.eviction.discard_leaves, 1);
        assert_eq!(row.reclaim.eviction.discard_pages, 1);
        assert_eq!(row.reclaim.tickets_started, 0);
    }
}
