use keel_engine_protocol::{
    Capabilities, Coverage, ExecMode, KindId, KvKindSpec, KvLayout, KvRankSpec, PartSpec,
    SamplingParams,
};
use keel_protocol::{ApiError, Envelope, Surface};
use keel_router::policy::defaults::{DefaultRouterPolicy, default_policy};
use keel_router::wire::{
    AdminReplicaRecoverReq, HostPoolRegistration, ManagedRegistration, NodeHeartbeatMsg,
    PrefillDoneMsg, PrefillLeadTriggerMsg, RegisterNodeReq, ReplicaHealthState, ReplicaLoadReport,
    ReplicaReattachedReq, ReplicaRecoveryMode, ReplicaRegionsInvalidatedMsg, ReplicaRegistration,
};
use keel_router::{
    CacheDomain, CacheTier, HandoffDesc, HeartbeatOutcome, IncarnationId, IngressReturn, NodeId,
    NodeLifecycle, PageKey, PartWire, PreprocessedJob, RegionExport, RegionId, ReplicaId,
    ReplicaRole, ReqId, Router, RouterAction, RouterConfig, StorageScope, TierId,
};

fn report_health(
    router: &mut Router<DefaultRouterPolicy>,
    node_id: NodeId,
    replica_id: ReplicaId,
    epoch: u64,
    healthy: bool,
) {
    let node = router.cluster().node(node_id).unwrap();
    let hb = NodeHeartbeatMsg {
        generation: node.assignment_generation,
        incarnation: node.incarnation,
        node_id,
        group_usage: vec![],
        preprocess: None,
        replicas: vec![ReplicaLoadReport {
            replica_id,
            replica_epoch: epoch,
            healthy,
            health_state: ReplicaHealthState::Online { epoch },
            ..Default::default()
        }],
        transfer_lanes: Default::default(),
    };
    assert_eq!(router.apply_heartbeat(&hb), HeartbeatOutcome::Accepted);
}

fn test_caps(model: &str, max_seqs: u32) -> Capabilities {
    Capabilities {
        scheduling: Default::default(),
        replay: None,
        protocol_version: 1,
        engine_name: "mock".into(),
        build_id: "test".into(),
        model_id: model.into(),
        cache_compat: format!("{:032x}", 0x7777u128),
        page_tokens: 4,
        vocab_size: 128,
        max_seqs,
        max_batch_tokens: 512,
        max_queue_depth: 4,
        modes: vec![
            ExecMode::Prefill,
            ExecMode::ChunkedPrefill,
            ExecMode::Decode,
        ],
        buckets: vec![],
        features: vec![],
        kv_kinds: vec![
            KvKindSpec {
                id: KindId(0),
                name: "kv".into(),
                coverage: Coverage::EveryPage,
                schema: Default::default(),
                ranks: vec![KvRankSpec {
                    rank: 0,
                    slot_bytes: 64,
                    parts: vec![PartSpec { offset: 0, len: 64 }],
                    gpu_ordinal: Some(0),
                    gpu_uuid: None,
                    numa: None,
                    layout: KvLayout::SlotMajor,
                    part_ids: vec![],
                    dtype: "bf16".into(),
                    packing: String::new(),
                }],
            },
            KvKindSpec {
                id: KindId(1),
                name: "handoff".into(),
                coverage: Coverage::Handoff,
                schema: Default::default(),
                ranks: vec![KvRankSpec {
                    rank: 0,
                    slot_bytes: 64,
                    parts: vec![PartSpec { offset: 0, len: 64 }],
                    gpu_ordinal: Some(0),
                    gpu_uuid: None,
                    numa: None,
                    layout: KvLayout::SlotMajor,
                    part_ids: vec![],
                    dtype: "bf16".into(),
                    packing: String::new(),
                }],
            },
        ],
        extensions: serde_json::json!({
            "handoff": format!("{:032x}", 0x8888u128),
        }),
    }
}

fn mock_exports(node: NodeId, desc_tag: u8) -> Vec<RegionExport> {
    vec![
        RegionExport {
            mapping_generation: 0,
            incarnation: 1,
            generation: 1,
            region: RegionId(0),
            node,
            kind: KindId(0),
            rank: 0,
            slots: 32,
            parts: vec![PartWire {
                base: 0,
                stride: 64,
                len: 64,
            }],
            sharding: vec![],
            transport_desc: vec![desc_tag; 8],
        },
        RegionExport {
            mapping_generation: 0,
            incarnation: 1,
            generation: 1,
            region: RegionId(1),
            node,
            kind: KindId(1),
            rank: 0,
            slots: 8,
            parts: vec![PartWire {
                base: 0,
                stride: 64,
                len: 64,
            }],
            sharding: vec![],
            transport_desc: vec![desc_tag; 8],
        },
    ]
}

fn make_job(req_id: u64, model: &str, domain: &CacheDomain) -> PreprocessedJob {
    let tokens: Vec<u32> = (0..16).map(|i| 10 + i).collect();
    let keys: Vec<PageKey> = (1..=4u128)
        .map(|i| PageKey(req_id as u128 * 100 + i))
        .collect();
    PreprocessedJob {
        trace_id: 0,
        tokenizer_id: None,
        req_id: ReqId(req_id),
        model_id: model.into(),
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
        max_new_tokens: 8,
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
            proc_name: "gw".into(),
            ep_id: 1,
            link_addr: None,
        },
    }
}

fn register_prefill_node(
    router: &mut Router<DefaultRouterPolicy>,
    name: &str,
    caps: &Capabilities,
    incarnation: u64,
    with_host_pool: bool,
) -> (NodeId, ReplicaId, Vec<RegionId>, Vec<RegionId>) {
    let domain = CacheDomain::from_capabilities(caps);
    let host_pools = if with_host_pool {
        vec![HostPoolRegistration {
            tier: CacheTier::HostLocal,
            domain: domain.clone(),
            slots_per_kind: vec![(KindId(0), 64)],
            exports: vec![RegionExport {
                mapping_generation: 0,
                incarnation,
                generation: 1,
                region: RegionId(0),
                node: NodeId(0),
                kind: KindId(0),
                rank: 0,
                slots: 64,
                parts: vec![PartWire {
                    base: 0,
                    stride: 64,
                    len: 64,
                }],
                sharding: vec![],
                transport_desc: vec![0xAA; 8],
            }],
            handoff_staging_slots: 0,
            staging_exports: vec![],
            scope: StorageScope::Local,
        }]
    } else {
        vec![]
    };
    let reply = router
        .register_node(
            RegisterNodeReq {
                proc_name: name.into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: format!("loopback:{name}"),
                host_mem_bytes: 1 << 30,
                preprocess: None,
                host_pools,
                frontier_pools: vec![],
                replicas: vec![ReplicaRegistration::Managed(ManagedRegistration {
                    base_slots_per_kind: vec![],
                    active_slots_per_kind: vec![],
                    receipt: None,
                    role: ReplicaRole::Prefill,
                    tier: None,
                    ep_name: "p0".into(),
                    capabilities: caps.clone(),
                    slots_per_kind: vec![32, 8],
                    exports: mock_exports(NodeId(0), 0x11),
                })],
                node_id: None,
                incarnation: IncarnationId(incarnation),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .expect("register prefill node");
    let rep = &reply.replicas[0];
    let gpu_regions = rep.workspace().unwrap().workspace_regions.clone();
    let host_regions: Vec<RegionId> = reply
        .host_pools
        .iter()
        .flat_map(|(_, regs)| regs.iter().map(|&(_, r)| r))
        .collect();
    (reply.node_id, rep.replica_id, gpu_regions, host_regions)
}

fn register_decode_node(
    router: &mut Router<DefaultRouterPolicy>,
    name: &str,
    caps: &Capabilities,
    incarnation: u64,
) -> (NodeId, ReplicaId) {
    let reply = router
        .register_node(
            RegisterNodeReq {
                proc_name: name.into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: format!("loopback:{name}"),
                host_mem_bytes: 0,
                preprocess: None,
                host_pools: vec![],
                frontier_pools: vec![],
                replicas: vec![ReplicaRegistration::Managed(ManagedRegistration {
                    base_slots_per_kind: vec![],
                    active_slots_per_kind: vec![],
                    receipt: None,
                    role: ReplicaRole::Decode,
                    tier: Some(TierId::new("default")),
                    ep_name: "d0".into(),
                    capabilities: caps.clone(),
                    slots_per_kind: vec![32, 8],
                    exports: mock_exports(NodeId(0), 0x22),
                })],
                node_id: None,
                incarnation: IncarnationId(incarnation),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .expect("register decode node");
    (reply.node_id, reply.replicas[0].replica_id)
}

#[test]
fn cold_workspace_survives_other_node_withdrawal_only_while_owned() {
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let caps = test_caps("recovery", 8);
    let (node_id, replica_id, regions, _) =
        register_prefill_node(&mut router, "p", &caps, 1, false);
    let (decoder, _) = register_decode_node(&mut router, "d", &caps, 2);
    let pool = router.cluster().replica(replica_id).unwrap().workspace_pool;
    let invalidate = |retired_region_ids, replica_epoch| ReplicaRegionsInvalidatedMsg {
        node_id,
        incarnation: IncarnationId(1),
        assignment_generation: 0,
        replica_id,
        replica_epoch,
        retired_region_ids,
        reason: "cold rebuild".into(),
    };
    router.on_replica_regions_invalidated(invalidate(regions, 0));
    router.on_node_down(decoder);
    router.step();
    let reply = router
        .on_replica_reattached(ReplicaReattachedReq {
            base_slots_per_kind: vec![],
            active_slots_per_kind: vec![],
            node_id,
            incarnation: IncarnationId(1),
            assignment_generation: 0,
            replica_id,
            replica_epoch: 1,
            mode: ReplicaRecoveryMode::ColdRebuild,
            retired_region_ids: vec![],
            new_region_exports: mock_exports(node_id, 0x99),
            slots_per_kind: vec![32, 8],
            capabilities: caps,
            receipt: None,
        })
        .unwrap();
    report_health(&mut router, node_id, replica_id, 1, true);
    assert_eq!(
        router.cluster().replica(replica_id).unwrap().workspace_pool,
        pool
    );
    assert_eq!(router.cache().pool_kind_quota(pool, KindId(0)), Some(32));
    router.on_replica_regions_invalidated(invalidate(reply.new_global_region_ids, 1));
    router.on_node_down(node_id);
    assert_eq!(router.cache().pool_quota(pool), None);
}

#[test]
fn split_brain_guard_blocks_bare_heartbeat_until_replica_reattached() {
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let caps = test_caps("resilience-model", 8);
    let (node_id, rep_id, orig_gpu_regions, host_regions) =
        register_prefill_node(&mut router, "node-p1", &caps, 1, true);
    let (_d_node, _d_rep) = register_decode_node(&mut router, "node-d1", &caps, 2);

    // 1. Mark replica unhealthy (Recovering) via heartbeat at epoch 0.
    let outcome = router.apply_heartbeat(&NodeHeartbeatMsg {
        generation: 0,
        group_usage: vec![],
        node_id,
        preprocess: None,
        replicas: vec![ReplicaLoadReport {
            replica_id: rep_id,
            healthy: false,
            replica_epoch: 0,
            health_state: ReplicaHealthState::Recovering {
                epoch: 0,
                mode: ReplicaRecoveryMode::ColdRebuild,
                attempt: 1,
                reason: "injected crash".into(),
            },
            ..Default::default()
        }],
        incarnation: IncarnationId(1),
        transfer_lanes: Default::default(),
    });
    assert_eq!(outcome, HeartbeatOutcome::Accepted);
    assert!(!router.cluster().replica(rep_id).unwrap().healthy);

    // 2. Bare heartbeat claims healthy=true with newer replica_epoch=1 BEFORE REPLICA_REATTACHED.
    // Split-brain guard MUST reject premature re-enabling of routing!
    let outcome = router.apply_heartbeat(&NodeHeartbeatMsg {
        generation: 0,
        group_usage: vec![],
        node_id,
        preprocess: None,
        replicas: vec![ReplicaLoadReport {
            replica_id: rep_id,
            healthy: true,
            replica_epoch: 1,
            health_state: ReplicaHealthState::Online { epoch: 1 },
            ..Default::default()
        }],
        incarnation: IncarnationId(1),
        transfer_lanes: Default::default(),
    });
    assert_eq!(outcome, HeartbeatOutcome::Accepted);
    let rep = router.cluster().replica(rep_id).unwrap();
    assert!(
        !rep.healthy,
        "bare heartbeat with newer epoch must NOT re-enable routing before REPLICA_REATTACHED"
    );
    assert_eq!(rep.replica_epoch, 0);

    // 3. Invalidate ONLY the failed replica's GPU regions; Host KV regions must remain intact!
    router.on_replica_regions_invalidated(ReplicaRegionsInvalidatedMsg {
        node_id,
        incarnation: IncarnationId(1),
        assignment_generation: 0,
        replica_id: rep_id,
        replica_epoch: 0,
        retired_region_ids: orig_gpu_regions.clone(),
        reason: "quarantined GPU region".into(),
    });
    report_health(&mut router, node_id, rep_id, 0, true);
    assert!(!router.cluster().replica(rep_id).unwrap().healthy);
    for &old_r in &orig_gpu_regions {
        assert!(router.cluster().region(old_r).is_none());
    }
    for &host_r in &host_regions {
        assert!(
            router.cluster().region(host_r).is_some(),
            "Host KV region must be 100% preserved during single-replica region invalidation"
        );
    }
    let actions = router.take_actions();
    assert!(
        actions.iter().any(|a| matches!(
            a,
            RouterAction::RegionFailed { msg, .. } if msg.retired_through.is_none() && msg.dead_node == node_id && msg.regions == orig_gpu_regions
        )),
        "surviving peer must receive partial RegionFailed without dropping live peer"
    );

    // 4. Complete explicit REPLICA_REATTACHED (ColdRebuild, epoch=1).
    let req = ReplicaReattachedReq {
        base_slots_per_kind: vec![],
        active_slots_per_kind: vec![],
        node_id,
        incarnation: IncarnationId(1),
        assignment_generation: 0,
        replica_id: rep_id,
        replica_epoch: 1,
        mode: ReplicaRecoveryMode::ColdRebuild,
        retired_region_ids: vec![],
        new_region_exports: mock_exports(node_id, 0x99),
        slots_per_kind: vec![32, 8],
        capabilities: caps.clone(),
        receipt: None,
    };
    let reply = router
        .on_replica_reattached(req.clone())
        .expect("cold rebuild reattach succeeds");
    assert_eq!(reply.replica_epoch, 1);
    assert_eq!(reply.new_global_region_ids.len(), 2);
    for &new_r in &reply.new_global_region_ids {
        assert!(
            !orig_gpu_regions.contains(&new_r),
            "fresh global RegionIds must never reuse retired RegionIds"
        );
        let meta = router
            .cluster()
            .region(new_r)
            .expect("new region registered");
        assert_eq!(meta.exports[0].transport_desc, vec![0x99; 8]);
    }
    // Until the worker installs the returned IDs, neither a stale heartbeat nor
    // the RPC response itself can prove that the new layouts are usable.
    assert!(!router.cluster().replica(rep_id).unwrap().healthy);
    report_health(&mut router, node_id, rep_id, 0, true);
    assert!(!router.cluster().replica(rep_id).unwrap().healthy);
    report_health(&mut router, node_id, rep_id, 1, true);
    let rep = router.cluster().replica(rep_id).unwrap();
    assert!(rep.healthy);
    assert_eq!(rep.replica_epoch, 1);
    assert_eq!(rep.health_state, ReplicaHealthState::Online { epoch: 1 });

    // 5. Idempotent duplicate (epoch == 1) succeeds with same regions; stale (epoch == 0) rejected.
    let dup = router
        .on_replica_reattached(req.clone())
        .expect("idempotent");
    assert_eq!(dup.new_global_region_ids, reply.new_global_region_ids);
    let mut changed = req.clone();
    changed.new_region_exports = mock_exports(node_id, 0x66);
    assert!(router.on_replica_reattached(changed).is_err());
    let mut bad_cold = req.clone();
    bad_cold.replica_epoch += 1;
    bad_cold
        .retired_region_ids
        .clone_from(&reply.new_global_region_ids);
    bad_cold.slots_per_kind.clear();
    assert!(router.on_replica_reattached(bad_cold).is_err());
    let mut bad_hot = req.clone();
    bad_hot.replica_epoch += 1;
    bad_hot.mode = ReplicaRecoveryMode::HotReattach;
    bad_hot.new_region_exports.clear();
    bad_hot
        .retired_region_ids
        .clone_from(&reply.new_global_region_ids);
    assert!(router.on_replica_reattached(bad_hot.clone()).is_err());
    bad_hot.retired_region_ids.clear();
    bad_hot.slots_per_kind[0] += 1;
    assert!(router.on_replica_reattached(bad_hot).is_err());
    let rep = router.cluster().replica(rep_id).unwrap();
    assert_eq!(rep.workspace_regions, reply.new_global_region_ids);
    assert!(rep.healthy);
    assert_eq!(router.on_replica_reattached(req.clone()).unwrap(), reply);
    let mut stale = req;
    stale.replica_epoch = 0;
    assert!(router.on_replica_reattached(stale).is_err());

    // 6. Admin recover on unknown replica returns ok=false, node_id=None (404); on live returns ok=true.
    let missing = router.handle_admin_replica_recover(AdminReplicaRecoverReq {
        replica_id: ReplicaId(999),
        force_cold: false,
    });
    assert!(!missing.ok && missing.node_id.is_none());

    let ok = router.handle_admin_replica_recover(AdminReplicaRecoverReq {
        replica_id: rep_id,
        force_cold: true,
    });
    assert!(ok.ok);
    assert_eq!(ok.node_id, Some(node_id));
    assert_eq!(ok.lifecycle, Some(NodeLifecycle::Active));
    assert!(router.take_actions().into_iter().any(|a| matches!(
        a,
        RouterAction::RecoverReplica { node_id: n, cmd }
            if n == node_id && cmd.replica_id == rep_id && cmd.force_cold
    )));
}

#[test]
fn single_replica_crash_retries_prefill_and_poison_pill_guard_stops_domino_crash() {
    let cfg = RouterConfig {
        max_replica_crash_retries: 1,
        ..RouterConfig::default()
    };
    let mut router = Router::new(default_policy(), cfg);
    let caps = test_caps("poison-model", 8);
    let domain = CacheDomain::from_capabilities(&caps);

    let (p1_node, p1, _, _) = register_prefill_node(&mut router, "node-p1", &caps, 1, false);
    let (p2_node, p2, _, _) = register_prefill_node(&mut router, "node-p2", &caps, 2, false);
    let (_p3_node, p3, _, _) = register_prefill_node(&mut router, "node-p3", &caps, 3, false);
    let (_d_node, _d1) = register_decode_node(&mut router, "node-d1", &caps, 4);

    // Submit one request and dispatch it to its first Prefill replica.
    let job = make_job(101, "poison-model", &domain);
    assert!(router.submit_job(job).accepted);
    router.step();
    let first_p = router
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } => Some(cmd.replica_id),
            _ => None,
        })
        .expect("initial RunPrefill dispatched");
    let first_node = if first_p == p1 {
        p1_node
    } else if first_p == p2 {
        p2_node
    } else {
        panic!("unexpected first prefill {first_p:?}");
    };
    let first_inc = router.cluster().node(first_node).unwrap().incarnation;

    // Crash the first Prefill replica: request MUST transparently fail over onto a healthy sibling!
    router.apply_heartbeat(&NodeHeartbeatMsg {
        generation: 0,
        group_usage: vec![],
        node_id: first_node,
        preprocess: None,
        replicas: vec![ReplicaLoadReport {
            replica_id: first_p,
            healthy: false,
            health_state: ReplicaHealthState::Quarantined {
                epoch: 0,
                reason: "crashed on request 101".into(),
                failures_in_window: 1,
                hardware_fault: false,
            },
            ..Default::default()
        }],
        incarnation: first_inc,
        transfer_lanes: Default::default(),
    });
    let actions = router.take_actions();
    assert!(
        !actions
            .iter()
            .any(|a| matches!(a, RouterAction::JobFailed { .. })),
        "first replica crash must transparently retry onto healthy sibling instead of failing"
    );

    // Next step dispatches the retried request onto a DIFFERENT healthy Prefill replica.
    router.step();
    let second_p = router
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } => Some(cmd.replica_id),
            _ => None,
        })
        .expect("retried RunPrefill dispatched to healthy sibling");
    assert_ne!(second_p, first_p);

    // Now simulate the SAME poison-pill request crashing the second Prefill replica too!
    // Even though a 3rd healthy Prefill replica exists, poison-pill guard MUST abort immediately!
    let second_node = router.cluster().replica(second_p).unwrap().node_id;
    let second_inc = router.cluster().node(second_node).unwrap().incarnation;
    assert!(
        router.cluster().replica(p3).unwrap().healthy,
        "third sibling is still healthy"
    );
    router.apply_heartbeat(&NodeHeartbeatMsg {
        generation: 0,
        group_usage: vec![],
        node_id: second_node,
        preprocess: None,
        replicas: vec![ReplicaLoadReport {
            replica_id: second_p,
            healthy: false,
            health_state: ReplicaHealthState::Quarantined {
                epoch: 0,
                reason: "crashed on poison request 101".into(),
                failures_in_window: 1,
                hardware_fault: false,
            },
            ..Default::default()
        }],
        incarnation: second_inc,
        transfer_lanes: Default::default(),
    });
    let failed = router
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::JobFailed { msg, .. } => Some(msg),
            _ => None,
        })
        .expect("poison-pill guard must immediately abort request on 2nd replica crash");
    assert_eq!(failed.req_id, ReqId(101));
    assert_eq!(failed.error.code, "replica_crash_poison_guard");
    assert_eq!(router.active_count(), 0);
    assert_eq!(router.prefill_queue_len(), 0);
}

#[test]
fn crashing_prefill_immediately_cancels_bound_remote_decode_and_retries_on_sibling() {
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let caps = test_caps("cascade-model", 8);
    let domain = CacheDomain::from_capabilities(&caps);

    let (p1_node, p1, _, _) = register_prefill_node(&mut router, "node-p1", &caps, 1, false);
    let (_p2_node, p2, _, _) = register_prefill_node(&mut router, "node-p2", &caps, 2, false);
    let (d1_node, d1) = register_decode_node(&mut router, "node-d1", &caps, 3);

    let job = make_job(202, "cascade-model", &domain);
    assert!(router.submit_job(job).accepted);
    router.step();
    let prefill_cmd = router
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } => Some(cmd),
            _ => None,
        })
        .expect("RunPrefill dispatched");
    let chosen_p = prefill_cmd.replica_id;
    let chosen_node = router.cluster().replica(chosen_p).unwrap().node_id;
    let chosen_inc = router.cluster().node(chosen_node).unwrap().incarnation;
    let other_p = if chosen_p == p1 { p2 } else { p1 };
    let _ = p1_node;

    // Trigger lead-step binding so Router binds remote Decode replica `d1` (`BoundPrefill`).
    router.on_prefill_lead_trigger(PrefillLeadTriggerMsg {
        req_id: ReqId(202),
        replica_id: chosen_p,
        prefill_lease: prefill_cmd.lease,
        computed_tokens: 12,
        remaining_tokens: 4,
        ready_full_pages: 3,
        remaining_steps_est: 1,
    });
    let bind_actions = router.take_actions();
    let prepare_decode = bind_actions
        .iter()
        .find_map(|a| match a {
            RouterAction::PrepareDecode { node_id, cmd } => Some((*node_id, cmd.clone())),
            _ => None,
        })
        .expect("Router must issue PrepareDecode to remote Decode node");
    assert_eq!(prepare_decode.0, d1_node);
    assert_eq!(prepare_decode.1.replica_id, d1);
    assert_eq!(router.cluster().replica(d1).unwrap().reserved_seqs, 1);

    // The failed producer has stopped admitting work, but its local DMA
    // may still be writing into the bound decoder's slots.
    let mut report = NodeHeartbeatMsg {
        generation: 0,
        group_usage: vec![],
        node_id: chosen_node,
        preprocess: None,
        replicas: vec![ReplicaLoadReport {
            replica_id: chosen_p,
            healthy: false,
            health_state: ReplicaHealthState::Recovering {
                epoch: 0,
                mode: ReplicaRecoveryMode::ColdRebuild,
                attempt: 1,
                reason: "prefill engine died".into(),
            },
            ..Default::default()
        }],
        incarnation: chosen_inc,
        transfer_lanes: Default::default(),
    };
    report.replicas[0].draining = true;
    router.apply_heartbeat(&report);
    assert!(!router.cluster().replica(chosen_p).unwrap().healthy);
    assert!(router.take_actions().is_empty());
    assert_eq!(router.cluster().replica(d1).unwrap().reserved_seqs, 1);
    assert_eq!(router.active_count(), 1);

    report.replicas[0].draining = false;
    router.apply_heartbeat(&report);
    let cascade_actions = router.take_actions();
    // 1. Remote Decode replica MUST receive immediate CancelOnNode and release reserved_seqs!
    assert!(
        cascade_actions.iter().any(|a| matches!(
            a,
            RouterAction::CancelOnNode { node_id, msg }
                if *node_id == d1_node && msg.req_id == ReqId(202) && msg.replica_id == Some(d1)
        )),
        "remote Decode replica must be cancelled immediately when bound Prefill crashes"
    );
    assert_eq!(
        router.cluster().replica(d1).unwrap().reserved_seqs,
        0,
        "remote Decode replica must release reserved sequence slots immediately"
    );
    // 2. Request MUST NOT fail; once Decode confirms preparation cancellation, it retries onto sibling Prefill!
    assert!(
        !cascade_actions
            .iter()
            .any(|a| matches!(a, RouterAction::JobFailed { .. }))
    );
    router.on_preparation_cancelled(ReqId(202), prepare_decode.1.lease);
    router.step();
    let retry_cmd = router
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } => Some(cmd),
            _ => None,
        })
        .expect("request must retry onto healthy sibling Prefill after remote Decode fence clears");
    assert_eq!(retry_cmd.replica_id, other_p);
}

#[test]
fn hot_reattach_excludes_recovering_workspace_from_sibling_loads_and_restores_on_reattach() {
    let cfg = RouterConfig {
        min_gather_tokens: 0,
        ..RouterConfig::default()
    };
    let mut router = Router::new(default_policy(), cfg);
    let caps = test_caps("hot-reattach-pool-model", 8);
    let domain = CacheDomain::from_capabilities(&caps);

    // Register ONE node hosting TWO sibling Prefill replicas + a Host KV pool (mirroring node-master).
    let reply = router
        .register_node(
            RegisterNodeReq {
                proc_name: "node-p-dual".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "loopback:node-p-dual".into(),
                host_mem_bytes: 1 << 30,
                preprocess: None,
                host_pools: vec![HostPoolRegistration {
                    tier: CacheTier::HostLocal,
                    domain: domain.clone(),
                    slots_per_kind: vec![(KindId(0), 64)],
                    exports: vec![RegionExport {
                        mapping_generation: 0,
                        incarnation: 1,
                        generation: 1,
                        region: RegionId(0),
                        node: NodeId(0),
                        kind: KindId(0),
                        rank: 0,
                        slots: 64,
                        parts: vec![PartWire {
                            base: 0,
                            stride: 64,
                            len: 64,
                        }],
                        sharding: vec![],
                        transport_desc: vec![0xAA; 8],
                    }],
                    handoff_staging_slots: 0,
                    staging_exports: vec![],
                    scope: StorageScope::Local,
                }],
                frontier_pools: vec![],
                replicas: vec![
                    ReplicaRegistration::Managed(ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![32, 8],
                        exports: mock_exports(NodeId(0), 0x11),
                    }),
                    ReplicaRegistration::Managed(ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p1".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![32, 8],
                        exports: mock_exports(NodeId(0), 0x12),
                    }),
                ],
                node_id: None,
                incarnation: IncarnationId(1),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .expect("register dual-prefill node");
    let node_id = reply.node_id;
    let p1 = reply.replicas[0].replica_id;
    let p2 = reply.replicas[1].replica_id;
    let p1_kv = reply.replicas[0].workspace().unwrap().workspace_regions[0];
    let p2_kv = reply.replicas[1].workspace().unwrap().workspace_regions[0];
    let host_kv = reply.host_pools[0].1[0].1;
    let (_d_node, _d_rep) = register_decode_node(&mut router, "node-d1", &caps, 2);

    // Run request 301 so its 4 pages are sealed into whichever Prefill replica is chosen.
    let shared_keys: Vec<PageKey> = (1..=4u128).map(|i| PageKey(9000 + i)).collect();
    let mut job1 = make_job(301, "hot-reattach-pool-model", &domain);
    job1.page_keys = shared_keys.clone();
    assert!(router.submit_job(job1).accepted);
    router.step();
    let first_cmd = router
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } => Some(cmd),
            _ => None,
        })
        .expect("first prefill dispatched");
    let failing_rep = first_cmd.replica_id;
    let survivor_rep = if failing_rep == p1 { p2 } else { p1 };
    let (failing_kv, survivor_kv) = if failing_rep == p1 {
        (p1_kv, p2_kv)
    } else {
        (p2_kv, p1_kv)
    };

    // Complete prefill and seal all 4 pages strictly into `failing_rep`'s GPU workspace.
    router.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: ReqId(301),
            prefill_node: node_id,
            prefill_replica: failing_rep,
            prefill_lease: first_cmd.lease,
            sealed_pages: 4,
            first_token: 42,
            first_token_logprob: None,
            tail_pages: vec![],
            state_slots: vec![],
            prompt_usage: Default::default(),
        },
        sealed: shared_keys.iter().map(|&k| (k, vec![])).collect(),
        error: None,
    });
    let _ = router.take_actions();

    // Sanity check: while both replicas are Online, transfer from failing_kv -> survivor_kv is allowed.
    assert!(router.cluster().can_transfer(failing_kv, survivor_kv));
    assert!(router.cluster().can_transfer(host_kv, survivor_kv));

    // Transition `failing_rep` into Tier-1 HotReattach (regions fenced locally, preserved in directory).
    let outcome = router.apply_heartbeat(&NodeHeartbeatMsg {
        generation: 0,
        group_usage: vec![],
        node_id,
        preprocess: None,
        replicas: vec![
            ReplicaLoadReport {
                replica_id: failing_rep,
                healthy: false,
                replica_epoch: 0,
                health_state: ReplicaHealthState::Recovering {
                    epoch: 0,
                    mode: ReplicaRecoveryMode::HotReattach,
                    attempt: 1,
                    reason: "engine control socket disconnected".into(),
                },
                ..Default::default()
            },
            ReplicaLoadReport {
                replica_id: survivor_rep,
                healthy: true,
                replica_epoch: 0,
                health_state: ReplicaHealthState::Online { epoch: 0 },
                ..Default::default()
            },
        ],
        incarnation: IncarnationId(1),
        transfer_lanes: Default::default(),
    });
    assert_eq!(outcome, HeartbeatOutcome::Accepted);
    let _ = router.take_actions();

    // Recovering replica's GPU workspace MUST be excluded from transfer reachability,
    // while Host KV on the same node remains transferable.
    assert!(
        !router.cluster().can_transfer(failing_kv, survivor_kv),
        "HotReattach recovering replica's GPU workspace must NOT be transferable as a load source"
    );
    assert!(
        !router.cluster().can_transfer(survivor_kv, failing_kv),
        "HotReattach recovering replica's GPU workspace must NOT be transferable as a destination"
    );
    assert!(
        router.cluster().can_transfer(host_kv, survivor_kv),
        "Host KV on the same node must remain transferable during sibling HotReattach"
    );

    // Submit request 302 with the EXACT same prefix keys while `failing_rep` is in HotReattach.
    // Surviving sibling `survivor_rep` MUST NOT plan any loads sourcing from `failing_kv`!
    let mut job2 = make_job(302, "hot-reattach-pool-model", &domain);
    job2.page_keys = shared_keys.clone();
    assert!(router.submit_job(job2).accepted);
    router.step();
    let second_cmd = router
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } if cmd.job.req_id == ReqId(302) => Some(cmd),
            _ => None,
        })
        .expect("second prefill dispatched to healthy sibling");
    assert_eq!(second_cmd.replica_id, survivor_rep);
    assert!(
        second_cmd
            .loads
            .iter()
            .all(|copy| copy.src.region != failing_kv),
        "sibling replica must NEVER plan prefix loads from a HotReattach recovering replica's GPU workspace: {:?}",
        second_cmd.loads
    );
    assert_eq!(
        second_cmd.matched_pages, 0,
        "pages residing ONLY in the recovering replica's GPU workspace must be excluded"
    );

    // Complete HotReattach (`on_replica_reattached`) -> preserved pages become reusable again!
    let reply = router
        .on_replica_reattached(ReplicaReattachedReq {
            base_slots_per_kind: vec![],
            active_slots_per_kind: vec![],
            node_id,
            incarnation: IncarnationId(1),
            assignment_generation: 0,
            replica_id: failing_rep,
            replica_epoch: 1,
            mode: ReplicaRecoveryMode::HotReattach,
            retired_region_ids: vec![],
            new_region_exports: vec![],
            slots_per_kind: vec![32, 8],
            capabilities: caps.clone(),
            receipt: None,
        })
        .expect("HotReattach handshake succeeds");
    assert_eq!(reply.replica_epoch, 1);
    assert!(!router.cluster().can_transfer(failing_kv, survivor_kv));
    report_health(&mut router, node_id, failing_rep, 1, true);
    assert!(
        router.cluster().can_transfer(failing_kv, survivor_kv),
        "reattached replica GPU workspace must be re-enabled as transfer source once Online"
    );

    // Now submit request 303 with the same prefix keys -> preserved 4 pages are immediately reused!
    let mut job3 = make_job(303, "hot-reattach-pool-model", &domain);
    job3.page_keys = shared_keys;
    assert!(router.submit_job(job3).accepted);
    router.step();
    let third_cmd = router
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } if cmd.job.req_id == ReqId(303) => Some(cmd),
            _ => None,
        })
        .expect("third prefill dispatched after HotReattach");
    assert_eq!(third_cmd.replica_id, failing_rep);
    let active = router.active_count();
    report_health(&mut router, node_id, failing_rep, 0, false);
    assert!(router.take_actions().is_empty());
    assert_eq!(router.active_count(), active);
    assert_eq!(
        third_cmd.matched_pages, 4,
        "HotReattach must preserve and restore the recovered workspace's cached pages"
    );
}

#[test]
fn transient_prefill_admission_busy_retries_cleanly_without_client_error() {
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let caps = test_caps("busy-retry-model", 8);
    let domain = CacheDomain::from_capabilities(&caps);
    let (p_node, p1, _, _) = register_prefill_node(&mut router, "node-p1", &caps, 1, false);
    let (_d_node, _d1) = register_decode_node(&mut router, "node-d1", &caps, 2);

    let job = make_job(401, "busy-retry-model", &domain);
    assert!(router.submit_job(job).accepted);
    router.step();
    let first_cmd = router
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } => Some(cmd),
            _ => None,
        })
        .expect("initial prefill dispatched");
    assert_eq!(first_cmd.replica_id, p1);

    // Simulate a transient admission rejection (`replica_busy`) reported back by the node.
    router.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: ReqId(401),
            prefill_node: p_node,
            prefill_replica: p1,
            prefill_lease: first_cmd.lease,
            sealed_pages: 0,
            first_token: 0,
            first_token_logprob: None,
            tail_pages: vec![],
            state_slots: vec![],
            prompt_usage: Default::default(),
        },
        sealed: vec![],
        error: Some(ApiError::unavailable(
            "replica_busy",
            "managed admission temporarily unavailable",
        )),
    });
    let after_err = router.take_actions();
    assert!(
        !after_err
            .iter()
            .any(|a| matches!(a, RouterAction::JobFailed { .. })),
        "transient replica_busy must NOT surface a terminal client failure when retries remain"
    );

    router.step();
    let retry_cmd = router
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } if cmd.job.req_id == ReqId(401) => Some(cmd),
            _ => None,
        })
        .expect("router must re-dispatch prefill after transient replica_busy");
    assert_ne!(retry_cmd.lease, first_cmd.lease);
}

#[test]
fn failed_prefix_import_replans_without_the_broken_remote_mapping() {
    let mut router = Router::new(
        default_policy(),
        RouterConfig {
            min_gather_tokens: 0,
            ..Default::default()
        },
    );
    let caps = test_caps("import-retry", 8);
    let domain = CacheDomain::from_capabilities(&caps);
    let (owner, p1, _, _) = register_prefill_node(&mut router, "origin", &caps, 1, false);
    register_decode_node(&mut router, "decode", &caps, 2);
    let seed = make_job(501, "import-retry", &domain);
    let keys = seed.page_keys.clone();
    let dispatch = |router: &mut Router<DefaultRouterPolicy>| {
        router.step();
        router
            .take_actions()
            .into_iter()
            .find_map(|a| match a {
                RouterAction::RunPrefill { cmd, .. } => Some(cmd),
                _ => None,
            })
            .expect("prefill")
    };
    assert!(router.submit_job(seed).accepted);
    let cmd = dispatch(&mut router);
    let finish = |id, node, replica, lease, sealed_pages| HandoffDesc {
        req_id: ReqId(id),
        prefill_node: node,
        prefill_replica: replica,
        prefill_lease: lease,
        sealed_pages,
        first_token: 42,
        first_token_logprob: None,
        tail_pages: vec![],
        state_slots: vec![],
        prompt_usage: Default::default(),
    };
    router.on_prefill_done(PrefillDoneMsg {
        handoff: finish(501, owner, p1, cmd.lease, 4),
        sealed: keys.iter().map(|&k| (k, vec![])).collect(),
        error: None,
    });
    router.cancel_job(ReqId(501));
    let (target, p2, _, _) = register_prefill_node(&mut router, "target", &caps, 3, false);
    router
        .cluster_mut()
        .replica_mut(p1)
        .unwrap()
        .prefill_work
        .insert(
            keel_router::LeaseId(u64::MAX),
            keel_router::cluster::PrefillWork::new(10000, 10000),
        );
    let mut retry = make_job(502, "import-retry", &domain);
    retry.page_keys = keys;
    assert!(router.submit_job(retry).accepted);
    let remote = dispatch(&mut router);
    assert_eq!(remote.replica_id, p2);
    assert!(!remote.loads.is_empty());
    router.on_prefill_done(PrefillDoneMsg {
        handoff: finish(502, target, p2, remote.lease, 0),
        sealed: vec![],
        error: Some(ApiError::upstream(
            "region_import_failed",
            "peer unavailable",
        )),
    });
    let replay = dispatch(&mut router);
    assert_ne!(remote.lease, replay.lease);
    assert!(replay.loads.is_empty());
    assert!(replay.optional_frontier_loads.is_empty());
}

#[test]
fn bounded_wait_requires_a_compatible_recovering_decoder() {
    for (enabled, timeout, should_wait) in [(false, 10, false), (true, 0, false), (true, 10, true)]
    {
        let mut router = Router::new(
            default_policy(),
            RouterConfig {
                reject_when_no_healthy_replicas: true,
                queue_during_decode_recovery: enabled,
                max_prefill_queue_requests: 1,
                queue_timeout: std::time::Duration::from_secs(timeout),
                ..Default::default()
            },
        );
        let caps = test_caps("wait", 8);
        let domain = CacheDomain::from_capabilities(&caps);
        register_prefill_node(&mut router, "p", &caps, 1, false);
        let (node_id, replica_id) = register_decode_node(&mut router, "d", &caps, 2);
        let incarnation = IncarnationId(2);
        let mode = ReplicaRecoveryMode::HotReattach;
        router.apply_heartbeat(&NodeHeartbeatMsg {
            node_id,
            incarnation,
            generation: 0,
            group_usage: vec![],
            preprocess: None,
            transfer_lanes: Default::default(),
            replicas: vec![ReplicaLoadReport {
                replica_id,
                healthy: false,
                health_state: ReplicaHealthState::Recovering {
                    epoch: 0,
                    mode,
                    attempt: 1,
                    reason: "restart".into(),
                },
                ..Default::default()
            }],
        });
        let mut isolated = make_job(1, "wait", &domain);
        isolated.tier = TierId::new("isolated");
        assert!(!router.submit_job(isolated).accepted);
        assert_eq!(
            router.submit_job(make_job(2, "wait", &domain)).accepted,
            should_wait
        );
        if !should_wait {
            continue;
        }
        assert!(!router.submit_job(make_job(3, "wait", &domain)).accepted);
        router.step();
        assert_eq!(router.prefill_queue_len(), 1);
        assert!(
            !router
                .take_actions()
                .iter()
                .any(|a| matches!(a, RouterAction::RunPrefill { .. }))
        );
        router
            .on_replica_reattached(ReplicaReattachedReq {
                base_slots_per_kind: vec![],
                active_slots_per_kind: vec![],
                node_id,
                incarnation,
                assignment_generation: 0,
                replica_id,
                replica_epoch: 1,
                mode,
                retired_region_ids: vec![],
                new_region_exports: vec![],
                slots_per_kind: vec![32, 8],
                capabilities: caps.clone(),
                receipt: None,
            })
            .unwrap();
        report_health(&mut router, node_id, replica_id, 1, true);
        router.step();
        assert!(
            router
                .take_actions()
                .iter()
                .any(|a| matches!(a, RouterAction::RunPrefill { .. }))
        );
    }
}
