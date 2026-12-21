#[path = "retirement/receipts.rs"]
mod retired_receipts;

use std::collections::HashSet;
use std::time::Duration;

use keel_engine_protocol::{
    Capabilities, Coverage, ExecMode, KindId, KvKindSpec, KvLayout, KvRankSpec, PROTOCOL_VERSION,
    PartSpec, SamplingParams,
};
use keel_link::{CallOpts, EndpointOpts, Flush, Incoming, Link, LinkConfig, Prio, SendOpts, Watch};
use keel_protocol::{Envelope, Surface};
use keel_router::policy::defaults::{DefaultRouterPolicy, default_policy};
use keel_router::wire::{
    CLUSTER_INFO, ClusterInfoReq, DROP_MEDIA, FINISH_LEASE, FinishLeaseMsg, GrowLeaseReq,
    HandoffOffloadedMsg, HostPoolRegistration, KV_LOADED, KvLoadedMsg, LOCATE_PREPROCESS,
    LocatePreprocessReq, NodeHeartbeatMsg, PREFILL_DONE, PrefillDoneMsg, PrefillHandoffSentMsg,
    PrefillLeadTriggerMsg, PreprocessLoadReport, PreprocessWorkerInfo, REGISTER_NODE, RUN_PREFILL,
    ReclaimDoneMsg, RegisterNodeReq, ReplicaLoadReport, ReplicaRegistration, START_DECODE,
    SUBMIT_JOB, TRIM_SALT, TrimSaltReq,
};
use keel_router::{
    BillSalt, CacheDomain, CacheTier, DecodeSelectAction, HandoffDesc, HandoffLeadPolicy,
    IngressReturn, LeadStepHandoffPolicy, MediaBlobRef, NodeId, PageKey, PartWire, PoolId,
    PreTransferAction, PrefillProgressView, PreprocessedJob, PromptUsage, ReclaimPlan,
    RegionExport, RegionId, ReplicaId, ReplicaRole, ReqId, Router, RouterAction, RouterConfig,
    RouterEndpoint, SlotRef, TierId,
};

#[derive(Default)]
struct TestUsage {
    history: keel_pages::PrefixIndex<BillSalt, ()>,
    pending: std::collections::HashMap<ReqId, (BillSalt, Vec<PageKey>)>,
}

impl keel_router::UsagePolicy for TestUsage {
    fn stage(&mut self, job: &PreprocessedJob, _keys: Vec<PageKey>) {
        let keel_router::BillingIdentity::Explicit(salt) = job.billing else {
            panic!("expected salt")
        };
        let staged = (salt, job.page_keys.clone());
        assert!(self.pending.insert(job.req_id, staged).is_none());
    }

    fn domain<'a>(&'a self, _: &PreprocessedJob) -> Option<&'a str> {
        Some("team")
    }

    fn observe(&mut self, job: &PreprocessedJob) -> keel_router::UsageObservation {
        assert!(job.usage_seed.is_none() && job.usage_keys.is_empty());
        let (salt, keys) = &self.pending[&job.req_id];
        let pages = self.history.lookup(*salt, keys, |_| true);
        keel_router::UsageObservation {
            history_tokens: Some(pages * job.cache_domain.as_ref().unwrap().page_tokens),
            continuation: Some(keel_router::UsageContinuation {
                previous: *keys.last().unwrap(),
                block_tokens: 4,
            }),
        }
    }

    fn commit(&mut self, id: ReqId) {
        let (salt, keys) = &self.pending[&id];
        self.history.assign(*salt, keys, ());
    }

    fn finish(&mut self, id: ReqId, _: Option<&[PageKey]>) {
        assert!(self.pending.remove(&id).is_some());
    }

    fn cached_tokens(
        &self,
        _: &PreprocessedJob,
        _: keel_router::DispatchFacts,
        observation: keel_router::UsageObservation,
    ) -> u32 {
        observation.history_tokens.unwrap()
    }

    fn trim(&mut self, req: &TrimSaltReq) -> keel_router::wire::TrimSaltReply {
        let size = self.history.trim(
            req.salt,
            keel_pages::IndexSize {
                records: req.max_records,
                pages: req.max_pages,
            },
            |_| true,
        );
        keel_router::wire::TrimSaltReply {
            records: size.records,
            pages: size.pages,
        }
    }
}

fn post_prefill_policy() -> DefaultRouterPolicy {
    let mut p = default_policy();
    p.handoff_lead = LeadStepHandoffPolicy::post_prefill();
    p
}

fn dispatch_with_worker_lead(router: &mut Router<DefaultRouterPolicy>) -> Vec<RouterAction> {
    router.step();
    let mut dispatch = router.take_actions();
    assert!(
        dispatch
            .iter()
            .all(|a| !matches!(a, RouterAction::PrepareDecode { .. }))
    );
    for action in &dispatch {
        if let RouterAction::RunPrefill { cmd, .. } = action {
            let computed_tokens = (cmd.matched_pages * 4).min(cmd.job.tokens.len() as u32);
            router.on_prefill_lead_trigger(PrefillLeadTriggerMsg {
                prefill_lease: cmd.lease,
                req_id: cmd.job.req_id,
                replica_id: cmd.replica_id,
                computed_tokens,
                remaining_tokens: cmd.job.tokens.len() as u32 - computed_tokens,
                ready_full_pages: cmd.matched_pages,
                remaining_steps_est: 1,
            });
        }
    }
    dispatch.extend(router.take_actions());
    dispatch
}

fn test_caps(model_id: &str, max_seqs: u32) -> Capabilities {
    Capabilities {
        scheduling: Default::default(),
        replay: None,
        protocol_version: PROTOCOL_VERSION,
        engine_name: "vllm-slave".into(),
        build_id: "test".into(),
        model_id: model_id.into(),
        cache_compat: format!("{:032x}", 0x1234u128),
        page_tokens: 4,
        vocab_size: 32000,
        max_seqs,
        max_batch_tokens: 4096,
        max_queue_depth: 4,
        modes: vec![ExecMode::Prefill, ExecMode::Decode, ExecMode::Mixed],
        features: Vec::new(),
        kv_kinds: vec![
            KvKindSpec {
                schema: Default::default(),
                id: KindId(0),
                name: "kv".into(),
                coverage: Coverage::EveryPage,
                ranks: vec![KvRankSpec {
                    rank: 0,
                    gpu_uuid: None,
                    gpu_ordinal: Some(0),
                    numa: Some(0),
                    slot_bytes: 1024,
                    parts: vec![PartSpec {
                        offset: 0,
                        len: 1024,
                    }],
                    layout: KvLayout::LayerMajor,
                    part_ids: vec![],
                    dtype: "u8".into(),
                    packing: "plain".into(),
                }],
            },
            KvKindSpec {
                schema: Default::default(),
                id: KindId(1),
                name: "swa_handoff".into(),
                coverage: Coverage::Handoff,
                ranks: vec![KvRankSpec {
                    rank: 0,
                    gpu_uuid: None,
                    gpu_ordinal: Some(0),
                    numa: Some(0),
                    slot_bytes: 256,
                    parts: vec![PartSpec {
                        offset: 0,
                        len: 256,
                    }],
                    layout: KvLayout::SlotMajor,
                    part_ids: vec![],
                    dtype: "u8".into(),
                    packing: "plain".into(),
                }],
            },
        ],
        buckets: Vec::new(),
        extensions: serde_json::Value::Null,
    }
}

fn make_job(req_id: u64, tier: &str, tokens: Vec<u32>, keys: Vec<u128>) -> PreprocessedJob {
    PreprocessedJob {
        trace_id: 0,
        tokenizer_id: None,
        cache_domain: None,
        req_id: ReqId(req_id),
        model_id: "test-model".into(),
        tier: TierId::new(tier),
        priority: 0,
        tenant: b"tenant-1".to_vec(),
        billing: Default::default(),
        usage_keys: Vec::new(),
        usage_seed: None,
        shared_page_keys: false,
        tokens,
        page_keys: keys.into_iter().map(PageKey).collect(),
        media_spans: Vec::new(),
        media_blobs: Vec::new(),
        sampling: SamplingParams::default(),
        max_new_tokens: 16,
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
        ingress: IngressReturn {
            proc_name: "gw-0".into(),
            ep_id: 1,
            link_addr: None,
        },
    }
}

#[test]
fn pooled_preprocess_routing_local_fast_path_and_remote_offload() {
    let mut router = Router::new(default_policy(), RouterConfig::default());

    let gw_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "gw-node".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "".into(),
                host_mem_bytes: 32 << 30,
                preprocess: Some(PreprocessWorkerInfo {
                    ep_name: "preprocess".into(),
                    models: vec!["test-model".into()],
                    cpu_cores: 8,
                    stash_capacity_bytes: 1 << 30,
                }),
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: Vec::new(),
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();

    let gpu_host_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "gpu-node-1".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "".into(),
                host_mem_bytes: 512 << 30,
                preprocess: Some(PreprocessWorkerInfo {
                    ep_name: "preprocess".into(),
                    models: vec!["test-model".into()],
                    cpu_cores: 64,
                    stash_capacity_bytes: 16 << 30,
                }),
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: Vec::new(),
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();

    // Small text request stays on gateway local fast path.
    let small = router
        .locate_preprocess(&LocatePreprocessReq {
            tier: Default::default(),
            model_id: Some("test-model".into()),
            body_bytes: 2048,
            has_media_hint: false,
            affinity_key: None,
            gateway_proc: "gw-node".into(),
        })
        .expect("locate small");
    assert_eq!(small.worker_node, gw_reg.node_id);

    // An idle local worker has no shared slots but still protects its reserved tier.
    let free = |tier: &str, requests| keel_router::wire::PreprocessHeadroom {
        tier: tier.into(),
        requests,
        body_bytes: 2048,
        pixels: 0,
        media_bytes: 0,
    };
    router.apply_heartbeat(&keel_router::wire::NodeHeartbeatMsg {
        generation: 0,
        group_usage: Vec::new(),
        node_id: gw_reg.node_id,
        preprocess: Some(PreprocessLoadReport {
            headroom: vec![free("", 0), free("fast", 1)],
            ..Default::default()
        }),
        replicas: Vec::new(),
        incarnation: keel_router::IncarnationId::default(),
        transfer_lanes: Default::default(),
    });
    let mut locate = |name| {
        router
            .locate_preprocess(&LocatePreprocessReq {
                tier: TierId::new(name),
                model_id: Some("test-model".into()),
                body_bytes: 2048,
                has_media_hint: false,
                affinity_key: None,
                gateway_proc: "gw-node".into(),
            })
            .unwrap()
            .worker_node
    };
    assert_eq!(locate("bulk"), gpu_host_reg.node_id);
    assert_eq!(locate("fast"), gw_reg.node_id);

    // Mark gateway local worker busy and send a large media request -> offloaded to remote 64C host.
    router.apply_heartbeat(&keel_router::wire::NodeHeartbeatMsg {
        generation: 0,
        group_usage: Vec::new(),
        node_id: gw_reg.node_id,
        preprocess: Some(PreprocessLoadReport {
            headroom: vec![],
            inflight: 12,
            queued_bytes: 10 << 20,
            stash_used_bytes: 0,
            pressure: Default::default(),
        }),
        replicas: Vec::new(),
        incarnation: keel_router::IncarnationId::default(),
        transfer_lanes: Default::default(),
    });
    let large = router
        .locate_preprocess(&LocatePreprocessReq {
            tier: Default::default(),
            model_id: Some("test-model".into()),
            body_bytes: 4 << 20,
            has_media_hint: true,
            affinity_key: Some(42),
            gateway_proc: "gw-node".into(),
        })
        .expect("locate large");
    assert_eq!(large.worker_node, gpu_host_reg.node_id);
}

#[test]
fn pd_disaggregation_shared_prefill_tier_decode_and_early_p_lease_release() {
    run_split_decode(false);
}

#[test]
fn finish_drain_allows_live_decode_to_grow_without_reopening_admission() {
    run_split_decode(true);
}

fn run_split_decode(drain: bool) {
    let mut router = Router::new(post_prefill_policy(), RouterConfig::default());
    let caps = test_caps("test-model", 8);
    let domain = CacheDomain::from_capabilities(&caps);

    // Node 1: shared Prefill replica + LocalWarm & ClusterCold pooled Host KV.
    let p_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p-node".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "192.0.2.1:9000".into(),
                host_mem_bytes: 512 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: vec![
                    HostPoolRegistration {
                        tier: CacheTier::HostPool,
                        domain: domain.clone(),
                        slots_per_kind: vec![(KindId(0), 64)],
                        exports: Vec::new(),
                        handoff_staging_slots: 0,
                        staging_exports: Vec::new(),
                        scope: keel_router::StorageScope::Local,
                    },
                    HostPoolRegistration {
                        tier: CacheTier::HostLocal,
                        domain: domain.clone(),
                        slots_per_kind: vec![(KindId(0), 32)],
                        exports: Vec::new(),
                        handoff_staging_slots: 0,
                        staging_exports: Vec::new(),
                        scope: keel_router::StorageScope::Local,
                    },
                ],
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![32, 8],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let p_replica = p_reg.replicas[0].replica_id;

    // Node 2: Decode replica in "fast" tier.
    let d_fast_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "d-fast-node".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "192.0.2.2:9000".into(),
                host_mem_bytes: 512 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("fast")),
                        ep_name: "d-fast".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![32, 8],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let d_fast_replica = d_fast_reg.replicas[0].replica_id;

    // Node 3: Decode replica in "batch" tier.
    let d_econ_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "d-econ-node".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "192.0.2.3:9000".into(),
                host_mem_bytes: 512 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("batch")),
                        ep_name: "d-econ".into(),
                        capabilities: caps,
                        slots_per_kind: vec![32, 8],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let d_econ_replica = d_econ_reg.replicas[0].replica_id;

    // Submit two requests from different speed tiers -> both use the shared Prefill pool.
    let r1 = router.submit_job(make_job(
        1,
        "fast",
        vec![1, 2, 3, 4, 5, 6, 7, 8, 9],
        vec![101, 102],
    ));
    let r2 = router.submit_job(make_job(2, "batch", vec![6, 2, 3, 4, 5], vec![201]));
    assert!(r1.accepted && r2.accepted);

    router.step();
    let actions = router.take_actions();
    assert_eq!(actions.len(), 2);

    let mut prefill_cmds = Vec::new();
    for a in actions {
        match a {
            RouterAction::RunPrefill { cmd, .. } => {
                assert_eq!(cmd.replica_id, p_replica);
                prefill_cmds.push(cmd);
            }
            other => panic!("unexpected action {other:?}"),
        }
    }

    // Complete Prefill for both requests, sealing full pages.
    for cmd in &prefill_cmds {
        let sealed: Vec<(PageKey, Vec<SlotRef>)> =
            cmd.job.page_keys.iter().map(|&k| (k, Vec::new())).collect();
        let tail_slot = cmd.page_tables[0].1[cmd.job.page_keys.len()];
        let state_slot = cmd.private_slots[0];
        router.on_prefill_done(PrefillDoneMsg {
            handoff: HandoffDesc {
                req_id: cmd.job.req_id,
                prefill_node: p_reg.node_id,
                prefill_replica: p_replica,
                prefill_lease: cmd.lease,
                first_token: 99,
                first_token_logprob: None,
                sealed_pages: cmd.job.page_keys.len() as u32,
                tail_pages: vec![(KindId(0), tail_slot)],
                state_slots: vec![state_slot],
                prompt_usage: PromptUsage {
                    prompt_tokens: cmd.job.tokens.len() as u32,
                    cached_tokens: 0,
                    best_candidate_tokens: 0,
                    physical_hit_pages: 0,
                    history_tokens: None,
                    continuation: None,
                },
            },
            sealed,
            error: None,
        });
    }

    // Step dispatches req 1 -> d_fast_replica and req 2 -> d_econ_replica, with RDMA loads planned.
    router.step();
    let decode_actions = router.take_actions();
    assert_eq!(decode_actions.len(), 2);

    for a in decode_actions {
        match a {
            RouterAction::StartDecode { cmd, .. } => {
                if cmd.job.req_id == ReqId(1) {
                    assert_eq!(cmd.replica_id, d_fast_replica);
                    // 2 full pages from P + 1 tail + 1 handoff state slot.
                    assert_eq!(cmd.loads.len(), 2);
                    assert_eq!(cmd.handoff_loads.len(), 2);
                } else {
                    assert_eq!(cmd.replica_id, d_econ_replica);
                    assert_eq!(cmd.loads.len(), 1);
                    assert_eq!(cmd.handoff_loads.len(), 2);
                }
                // Decode finishes RDMA pull -> immediately releases Prefill lease!
                router.on_kv_loaded(KvLoadedMsg {
                    req_id: cmd.job.req_id,
                    ticket: cmd.load_ticket,
                    handoff: Some(keel_engine_protocol::TransferId(cmd.lease.0)),
                    ok: true,
                    error: None,
                });
                if drain && cmd.replica_id == d_fast_replica {
                    router
                        .submit_command(
                            d_fast_reg.node_id,
                            keel_router::NodeCommand::Drain(keel_router::DrainSpec {
                                cache: keel_router::CacheDisposition::Discard,
                                requests: keel_router::RequestDisposition::Finish,
                                ..Default::default()
                            }),
                        )
                        .unwrap();
                    assert_eq!(
                        router
                            .cluster()
                            .decode_replicas_in_tier(&TierId::new("fast"))
                            .count(),
                        0
                    );
                    let grow = |req_id| GrowLeaseReq {
                        req_id,
                        lease: cmd.lease,
                        first_page: cmd.page_tables[0].1.len() as u32,
                        additional_pages: 2,
                    };
                    assert!(router.on_grow_lease(grow(ReqId(2))).exhausted);
                    let result = router.on_grow_lease(grow(cmd.job.req_id));
                    assert!(!result.exhausted);
                    assert_eq!(result.granted[0].1.len(), 2);
                    assert_eq!(router.on_grow_lease(grow(cmd.job.req_id)), result);
                    assert_eq!(
                        router
                            .cluster()
                            .decode_replicas_in_tier(&TierId::new("fast"))
                            .count(),
                        0
                    );
                }
                // Finish Decode lease cleanly.
                router.on_finish_lease(FinishLeaseMsg {
                    output_keys: Vec::new(),
                    outputs: 0,
                    req_id: cmd.job.req_id,
                    lease: cmd.lease,
                    error: None,
                    physical_depth: 0,
                    confirmed_tokens: 0,
                });
            }
            other => panic!("unexpected decode action {other:?}"),
        }
    }
    assert_eq!(router.active_count(), 0);
}

#[test]
fn cancel_queued_job_reclaims_memory_and_drops_staged_media() {
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let mut job = make_job(77, "fast", vec![1, 2, 3, 4], vec![500]);
    job.media_blobs.push(MediaBlobRef {
        worker_proc: "host-worker-2".into(),
        worker_ep: "pp-custom".into(),
        worker_link_addr: None,
        blob_id: 9001,
        media_id: [7u8; 16],
        compressed_bytes: 512_000,
        target_width: 448,
        target_height: 448,
        grid_h: 2,
        grid_w: 2,
    });
    let reply = router.submit_job(job);
    assert!(reply.accepted);
    assert_eq!(router.prefill_queue_len(), 1);

    router.cancel_job(ReqId(77));
    assert_eq!(router.prefill_queue_len(), 0);

    let actions = router.take_actions();
    assert_eq!(actions.len(), 1);
    match &actions[0] {
        RouterAction::DropMedia {
            worker_proc,
            worker_ep,
            msg,
        } => {
            assert_eq!(worker_proc, "host-worker-2");
            assert_eq!(worker_ep, "pp-custom");
            assert_eq!(msg.req_id, ReqId(77));
            assert_eq!(msg.blob_ids, vec![9001]);
        }
        other => panic!("expected DropMedia, got {other:?}"),
    }
}

#[test]
fn router_endpoint_end_to_end_over_keel_link() {
    let link = Link::new(LinkConfig {
        name: "all-in-one".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    router_ep.watch(Watch::All);
    let mut node_ep = link.endpoint("node", EndpointOpts::default()).unwrap();
    let mut gw_ep = link.endpoint("gateway", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();

    let mut router_svc = RouterEndpoint::new(
        Router::new(post_prefill_policy(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );

    let caps = test_caps("test-model", 4);
    let reg_call = node_ep
        .call(
            router_addr,
            &REGISTER_NODE,
            RegisterNodeReq {
                proc_name: "all-in-one".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "".into(),
                host_mem_bytes: 64 << 30,
                preprocess: Some(PreprocessWorkerInfo {
                    ep_name: "preprocess".into(),
                    models: vec!["test-model".into()],
                    cpu_cores: 16,
                    stash_capacity_bytes: 1 << 30,
                }),
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![
                    ReplicaRegistration::Managed(keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    }),
                    ReplicaRegistration::Managed(keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("default")),
                        ep_name: "d0".into(),
                        capabilities: caps,
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    }),
                ],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            CallOpts::default(),
        )
        .unwrap();

    link.poll();
    router_svc.poll();
    link.poll();

    let reg_reply = match node_ep.poll().expect("reg reply") {
        Incoming::Reply { call, result } => {
            assert_eq!(call, reg_call);
            result.unwrap().take(&REGISTER_NODE).unwrap()
        }
        other => panic!("unexpected {other:?}"),
    };
    assert_eq!(reg_reply.replicas.len(), 2);

    // Gateway locates preprocess worker, then submits preprocessed job.
    let loc_call = gw_ep
        .call(
            router_addr,
            &LOCATE_PREPROCESS,
            LocatePreprocessReq {
                tier: Default::default(),
                model_id: Some("test-model".into()),
                body_bytes: 1024,
                has_media_hint: false,
                affinity_key: None,
                gateway_proc: "all-in-one".into(),
            },
            CallOpts::default(),
        )
        .unwrap();

    let sub_call = gw_ep
        .call(
            router_addr,
            &SUBMIT_JOB,
            make_job(10, "default", vec![10, 20, 30, 40, 50], vec![777]),
            CallOpts::default(),
        )
        .unwrap();

    link.poll();
    router_svc.poll();
    link.poll();

    // Gateway receives both replies.
    for _ in 0..2 {
        match gw_ep.poll().expect("gw reply") {
            Incoming::Reply { call, result } if call == loc_call => {
                let loc = result.unwrap().take(&LOCATE_PREPROCESS).unwrap();
                assert_eq!(loc.worker_ep, "preprocess");
            }
            Incoming::Reply { call, result } if call == sub_call => {
                let sub = result.unwrap().take(&SUBMIT_JOB).unwrap();
                assert!(sub.accepted);
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    // Node receives RunPrefill immediately!
    let prefill_cmd = match node_ep.poll().expect("run prefill") {
        Incoming::Message(env) => env.take(&RUN_PREFILL).unwrap(),
        other => panic!("unexpected {other:?}"),
    };
    assert_eq!(prefill_cmd.job.req_id, ReqId(10));

    // Node reports PrefillDone -> Router dispatches StartDecode.
    node_ep
        .send(
            router_addr,
            &PREFILL_DONE,
            PrefillDoneMsg {
                handoff: HandoffDesc {
                    req_id: ReqId(10),
                    prefill_node: reg_reply.node_id,
                    prefill_replica: prefill_cmd.replica_id,
                    prefill_lease: prefill_cmd.lease,
                    first_token: 42,
                    first_token_logprob: None,
                    sealed_pages: 1,
                    tail_pages: vec![(KindId(0), prefill_cmd.page_tables[0].1[1])],
                    state_slots: vec![prefill_cmd.private_slots[0]],
                    prompt_usage: PromptUsage {
                        prompt_tokens: 5,
                        cached_tokens: 0,
                        best_candidate_tokens: 0,
                        physical_hit_pages: 0,
                        history_tokens: None,
                        continuation: None,
                    },
                },
                sealed: vec![(PageKey(777), Vec::new())],
                error: None,
            },
            SendOpts {
                prio: Prio::Normal,
                flush: Flush::Now,
            },
        )
        .unwrap();

    link.poll();
    router_svc.poll();
    link.poll();

    let decode_cmd = match node_ep.poll().expect("start decode") {
        Incoming::Message(env) => env.take(&START_DECODE).unwrap(),
        other => panic!("unexpected {other:?}"),
    };
    assert_eq!(decode_cmd.handoff.first_token, 42);

    // Node finishes RDMA load and Decode lease.
    node_ep
        .send(
            router_addr,
            &KV_LOADED,
            KvLoadedMsg {
                req_id: ReqId(10),
                ticket: decode_cmd.load_ticket,
                handoff: Some(keel_engine_protocol::TransferId(decode_cmd.lease.0)),
                ok: true,
                error: None,
            },
            SendOpts::default(),
        )
        .unwrap();
    node_ep
        .send(
            router_addr,
            &FINISH_LEASE,
            FinishLeaseMsg {
                output_keys: Vec::new(),
                outputs: 0,
                req_id: ReqId(10),
                lease: decode_cmd.lease,
                error: None,
                physical_depth: 0,
                confirmed_tokens: 0,
            },
            SendOpts::default(),
        )
        .unwrap();

    link.poll();
    router_svc.poll();
    assert_eq!(router_svc.router().active_count(), 0);
    let _ = Duration::from_millis(1);
}

#[test]
fn multi_level_eviction_moves_pages_from_gpu_workspace_to_pooled_host_kv() {
    let mut policy = default_policy();
    // Trigger reclaim whenever free space drops below 50%.
    policy.cache.low_free_percent = 50;
    policy.cache.target_free_percent = 75;
    let mut router = Router::new(
        policy,
        RouterConfig {
            max_inflight_reclaim_moves_per_pool: 2,
            ..RouterConfig::default()
        },
    );

    let caps = test_caps("test-model", 4);
    let domain = CacheDomain::from_capabilities(&caps);

    let p_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p-node".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "192.0.2.1:9000".into(),
                host_mem_bytes: 512 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: vec![HostPoolRegistration {
                    tier: CacheTier::HostLocal,
                    domain: domain.clone(),
                    slots_per_kind: vec![(KindId(0), 16)],
                    exports: Vec::new(),
                    handoff_staging_slots: 0,
                    staging_exports: Vec::new(),
                    scope: keel_router::StorageScope::Local,
                }],
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps,
                        // Tight GPU workspace: only 4 EveryPage slots.
                        slots_per_kind: vec![4, 2],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let p_replica = p_reg.replicas[0].replica_id;
    let host_region = p_reg.host_pools[0].1[0].1;

    // Fill 3 of 4 GPU EveryPage slots (75% used -> below 50% free watermark) and release lease.
    let job = make_job(1, "default", vec![1; 12], vec![10, 20, 30]);
    assert!(router.submit_job(job).accepted);
    router.step();
    let cmd = match router.take_actions().pop().unwrap() {
        RouterAction::RunPrefill { cmd, .. } => cmd,
        other => panic!("unexpected {other:?}"),
    };
    router.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: ReqId(1),
            prefill_node: p_reg.node_id,
            prefill_replica: p_replica,
            prefill_lease: cmd.lease,
            first_token: 7,
            first_token_logprob: None,
            sealed_pages: 3,
            tail_pages: Vec::new(),
            state_slots: Vec::new(),
            prompt_usage: PromptUsage {
                prompt_tokens: 12,
                cached_tokens: 0,
                best_candidate_tokens: 0,
                physical_hit_pages: 0,
                history_tokens: None,
                continuation: None,
            },
        },
        sealed: vec![
            (PageKey(10), Vec::new()),
            (PageKey(20), Vec::new()),
            (PageKey(30), Vec::new()),
        ],
        error: None,
    });
    // Cancel from DecodeQueue to unpin the GPU lease while keeping sealed pages in GPU LRU.
    router.cancel_job(ReqId(1));
    let _ = router.take_actions();

    // Drive cache maintenance -> GPU pages must migrate to LocalWarm HostPool!
    router.drive_cache_maintenance();
    let actions = router.take_actions();
    let outstanding = |r: &Router<_>| {
        r.admin_cluster_status()
            .cache_pools
            .iter()
            .map(|p| p.reclaim.moves_in_flight)
            .sum::<u32>()
    };
    assert_eq!(outstanding(&router), 2);
    router.drive_cache_maintenance();
    assert!(router.take_actions().is_empty());
    let mut moved_to_host = 0usize;
    for action in actions {
        if let RouterAction::ReclaimMove { cmd, .. } = action {
            for copy in &cmd.copies {
                assert_eq!(copy.dst.region, host_region);
                moved_to_host += 1;
            }
            router.on_reclaim_done(keel_router::wire::ReclaimDoneMsg {
                ticket: cmd.ticket,
                ok: true,
            });
        }
    }
    assert_eq!(moved_to_host, 2);
    assert_eq!(outstanding(&router), 0);

    // Prefix remains cached in global directory (now served from Host KV pool!).
    let hit =
        router
            .cache()
            .query_prefix(&domain, &[PageKey(10), PageKey(20), PageKey(30)], &[], None);
    assert_eq!(hit.usable_pages, 3);
}

#[test]
fn multi_domain_cache_assigns_globally_unique_ids_without_collisions() {
    let mut router = Router::new(default_policy(), RouterConfig::default());

    let mut caps_a = test_caps("model-a", 4);
    caps_a.cache_compat = format!("{:032x}", 0xAAAA_1111u128);
    let dom_a = CacheDomain::from_capabilities(&caps_a);

    let mut caps_b = test_caps("model-b", 4);
    caps_b.cache_compat = format!("{:032x}", 0xBBBB_2222u128);
    let dom_b = CacheDomain::from_capabilities(&caps_b);

    let reg_a = router
        .register_node(
            RegisterNodeReq {
                proc_name: "node-a".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "192.0.2.17:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: vec![HostPoolRegistration {
                    tier: CacheTier::HostLocal,
                    domain: dom_a.clone(),
                    slots_per_kind: vec![(KindId(0), 16)],
                    exports: Vec::new(),
                    handoff_staging_slots: 0,
                    staging_exports: Vec::new(),
                    scope: keel_router::StorageScope::Local,
                }],
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p-a".into(),
                        capabilities: caps_a,
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();

    let reg_b = router
        .register_node(
            RegisterNodeReq {
                proc_name: "node-b".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "192.0.2.18:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: vec![HostPoolRegistration {
                    tier: CacheTier::HostLocal,
                    domain: dom_b.clone(),
                    slots_per_kind: vec![(KindId(0), 16)],
                    exports: Vec::new(),
                    handoff_staging_slots: 0,
                    staging_exports: Vec::new(),
                    scope: keel_router::StorageScope::Local,
                }],
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p-b".into(),
                        capabilities: caps_b,
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();

    let all_pools: Vec<PoolId> = vec![
        reg_a.host_pools[0].0,
        reg_a.replicas[0].workspace().unwrap().workspace_pool,
        reg_b.host_pools[0].0,
        reg_b.replicas[0].workspace().unwrap().workspace_pool,
    ];
    let unique_pools: HashSet<PoolId> = all_pools.iter().copied().collect();
    assert_eq!(unique_pools.len(), all_pools.len());

    let mut all_regions = Vec::new();
    all_regions.push(reg_a.host_pools[0].1[0].1);
    all_regions.extend_from_slice(&reg_a.replicas[0].workspace().unwrap().workspace_regions);
    all_regions.push(reg_b.host_pools[0].1[0].1);
    all_regions.extend_from_slice(&reg_b.replicas[0].workspace().unwrap().workspace_regions);
    let unique_regions: HashSet<RegionId> = all_regions.iter().copied().collect();
    assert_eq!(unique_regions.len(), all_regions.len());

    // Node ownership in ClusterState must remain distinct across both domains.
    for &r in &reg_a.replicas[0].workspace().unwrap().workspace_regions {
        assert_eq!(router.cluster().region(r).unwrap().node, reg_a.node_id);
    }
    for &r in &reg_b.replicas[0].workspace().unwrap().workspace_regions {
        assert_eq!(router.cluster().region(r).unwrap().node, reg_b.node_id);
    }

    // Submit jobs to both models and verify independent caching and failure isolation.
    let mut job_a = make_job(1, "default", vec![1; 8], vec![501, 502]);
    job_a.model_id = "model-a".into();
    let mut job_b = make_job(2, "default", vec![2; 8], vec![501, 502]);
    job_b.model_id = "model-b".into();
    assert!(router.submit_job(job_a).accepted);
    assert!(router.submit_job(job_b).accepted);
    router.step();
    for a in router.take_actions() {
        if let RouterAction::RunPrefill { node_id, cmd } = a {
            let sealed: Vec<_> = cmd.job.page_keys.iter().map(|&k| (k, Vec::new())).collect();
            router.on_prefill_done(PrefillDoneMsg {
                handoff: HandoffDesc {
                    req_id: cmd.job.req_id,
                    prefill_node: node_id,
                    prefill_replica: cmd.replica_id,
                    prefill_lease: cmd.lease,
                    first_token: 1,
                    first_token_logprob: None,
                    sealed_pages: 2,
                    tail_pages: Vec::new(),
                    state_slots: Vec::new(),
                    prompt_usage: PromptUsage::default(),
                },
                sealed,
                error: None,
            });
            router.cancel_job(cmd.job.req_id);
        }
    }
    let _ = router.take_actions();

    assert_eq!(
        router
            .cache()
            .query_prefix(&dom_a, &[PageKey(501), PageKey(502)], &[], None)
            .usable_pages,
        2
    );
    assert_eq!(
        router
            .cache()
            .query_prefix(&dom_b, &[PageKey(501), PageKey(502)], &[], None)
            .usable_pages,
        2
    );

    // Failing Node A must not wipe Model B's cached prefix.
    router.on_node_down(reg_a.node_id);
    assert_eq!(
        router
            .cache()
            .query_prefix(&dom_a, &[PageKey(501), PageKey(502)], &[], None)
            .usable_pages,
        0
    );
    assert_eq!(
        router
            .cache()
            .query_prefix(&dom_b, &[PageKey(501), PageKey(502)], &[], None)
            .usable_pages,
        2
    );
}

#[test]
fn dynamic_eviction_chain_rewires_regardless_of_registration_order() {
    let mut policy = default_policy();
    policy.prefill.extra_pages = 0;
    let mut router = Router::new(
        policy,
        RouterConfig {
            min_gather_tokens: 0,
            ..RouterConfig::default()
        },
    );
    let caps = test_caps("test-model", 4);
    let domain = CacheDomain::from_capabilities(&caps);

    // Node 1 registers GPU workspace + LocalWarm before any ClusterCold exists.
    let n1 = router
        .register_node(
            RegisterNodeReq {
                proc_name: "n1".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "192.0.2.33:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: vec![HostPoolRegistration {
                    tier: CacheTier::HostLocal,
                    domain: domain.clone(),
                    slots_per_kind: vec![(KindId(0), 4)],
                    exports: Vec::new(),
                    handoff_staging_slots: 0,
                    staging_exports: Vec::new(),
                    scope: keel_router::StorageScope::Local,
                }],
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p1".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![4, 2],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let warm1 = n1.host_pools[0].0;
    let gpu1 = n1.replicas[0].workspace().unwrap().workspace_pool;
    assert_eq!(router.cache().pool_next(gpu1), Some(warm1));
    assert_eq!(router.cache().pool_next(warm1), None);

    // Node 2 registers GPU workspace only (no LocalWarm, no ClusterCold yet).
    let n2 = router
        .register_node(
            RegisterNodeReq {
                proc_name: "n2".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "192.0.2.34:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p2".into(),
                        capabilities: caps,
                        slots_per_kind: vec![4, 2],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let gpu2 = n2.replicas[0].workspace().unwrap().workspace_pool;
    assert_eq!(router.cache().pool_next(gpu2), None);

    // Node 3 arrives later contributing ClusterCold -> must retroactively wire warm1 and gpu2.
    let n3 = router
        .register_node(
            RegisterNodeReq {
                proc_name: "n3".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "192.0.2.35:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: Vec::new(),
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let (cold_pool, cold_assigned) = router
        .register_pooled_tier(
            CacheTier::HostPool,
            domain.clone(),
            vec![(n3.node_id, vec![(KindId(0), 8)], Vec::new())],
        )
        .unwrap();
    let cold_rid = cold_assigned[0].2;

    assert_eq!(router.cache().pool_next(gpu1), Some(warm1));
    assert_eq!(router.cache().pool_next(warm1), Some(cold_pool));
    assert_eq!(router.cache().pool_next(gpu2), Some(cold_pool));

    // Reclaiming now evicts all the way into cold_pool.
    let job = make_job(1, "default", vec![1; 12], vec![901, 902, 903]);
    assert!(router.submit_job(job).accepted);
    router.step();
    let cmd = match router.take_actions().pop().unwrap() {
        RouterAction::RunPrefill { cmd, .. } => cmd,
        other => panic!("unexpected {other:?}"),
    };
    let used_pool = router
        .cluster()
        .replica(cmd.replica_id)
        .unwrap()
        .workspace_pool;
    let sealed: Vec<_> = cmd.job.page_keys.iter().map(|&k| (k, Vec::new())).collect();
    router.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: ReqId(1),
            prefill_node: router.cluster().replica(cmd.replica_id).unwrap().node_id,
            prefill_replica: cmd.replica_id,
            prefill_lease: cmd.lease,
            first_token: 9,
            first_token_logprob: None,
            sealed_pages: 3,
            tail_pages: Vec::new(),
            state_slots: Vec::new(),
            prompt_usage: PromptUsage::default(),
        },
        sealed,
        error: None,
    });
    router.cancel_job(ReqId(1));
    let _ = router.take_actions();

    if used_pool == gpu1 {
        router.drive_reclaim_chain(
            ReclaimPlan {
                pool: gpu1,
                kind: KindId(0),
                target_free: 4,
                max_nodes: 8,
            },
            0,
        );
        for a in router.take_actions() {
            if let RouterAction::ReclaimMove { cmd, .. } = a {
                router.on_reclaim_done(keel_router::wire::ReclaimDoneMsg {
                    ticket: cmd.ticket,
                    ok: true,
                });
            }
        }
        router.drive_reclaim_chain(
            ReclaimPlan {
                pool: warm1,
                kind: KindId(0),
                target_free: 4,
                max_nodes: 8,
            },
            0,
        );
    } else {
        router.drive_reclaim_chain(
            ReclaimPlan {
                pool: gpu2,
                kind: KindId(0),
                target_free: 4,
                max_nodes: 8,
            },
            0,
        );
    }
    let moved_to_cold: usize = router
        .take_actions()
        .into_iter()
        .filter_map(|a| match a {
            RouterAction::ReclaimMove { cmd, .. } => Some(cmd.copies),
            _ => None,
        })
        .flatten()
        .filter(|c| c.dst.region == cold_rid)
        .count();
    assert_eq!(moved_to_cold, 3);
}

#[test]
fn private_full_pages_survive_a_conflicted_pull_until_load_completion() {
    run_cancel_during_pull(true);
}

#[test]
fn cancel_during_transfer_to_decode_defers_source_release_until_kv_loaded_and_finish_lease() {
    run_cancel_during_pull(false);
}

fn run_cancel_during_pull(conflict: bool) {
    let mut router = Router::new(post_prefill_policy(), RouterConfig::default());
    let caps = test_caps("test-model", 4);

    let p_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p-node".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "192.0.2.49:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let d_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "d-node".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "192.0.2.50:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("fast")),
                        ep_name: "d0".into(),
                        capabilities: caps,
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let p_replica = p_reg.replicas[0].replica_id;
    let d_replica = d_reg.replicas[0].replica_id;

    assert!(
        router
            .submit_job(make_job(1, "fast", vec![1; 6], vec![101]))
            .accepted
    );
    router.step();
    let p_cmd = match router.take_actions().pop().unwrap() {
        RouterAction::RunPrefill { cmd, .. } => cmd,
        other => panic!("unexpected {other:?}"),
    };
    if conflict {
        router.cache_mut().mark_lease_conflicted(p_cmd.lease);
    }
    router.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: ReqId(1),
            prefill_node: p_reg.node_id,
            prefill_replica: p_replica,
            prefill_lease: p_cmd.lease,
            first_token: 42,
            first_token_logprob: None,
            sealed_pages: 1,
            tail_pages: vec![(KindId(0), p_cmd.page_tables[0].1[1])],
            state_slots: vec![p_cmd.private_slots[0]],
            prompt_usage: PromptUsage::default(),
        },
        sealed: if conflict {
            Vec::new()
        } else {
            vec![(PageKey(101), Vec::new())]
        },
        error: None,
    });
    router.step();
    let d_cmd = match router.take_actions().pop().unwrap() {
        RouterAction::StartDecode { cmd, .. } => cmd,
        other => panic!("unexpected {other:?}"),
    };

    if conflict {
        assert_eq!(d_cmd.handoff.sealed_pages, 0);
        assert!(
            d_cmd
                .handoff_loads
                .iter()
                .any(|c| c.src == p_cmd.page_tables[0].1[0] && c.dst == d_cmd.page_tables[0].1[0])
        );
        assert!(router.cache().lease_conflicted(d_cmd.lease));
    }

    // Cancel during TransferringToD: CancelOnNode goes to D, but prefill_lease stays pinned.
    router.cancel_job(ReqId(1));
    assert_eq!(
        router
            .cluster()
            .replica(d_replica)
            .unwrap()
            .load
            .active_seqs,
        0
    );
    let cancel_actions = router.take_actions();
    assert!(matches!(
        &cancel_actions[..],
        [RouterAction::CancelOnNode { node_id, msg }]
            if *node_id == d_reg.node_id && msg.req_id == ReqId(1)
    ));
    assert!(
        router.cache_mut().grow(p_cmd.lease, 0).is_ok(),
        "prefill lease must stay pinned until D confirms KV_LOADED"
    );
    assert!(router.cache_mut().grow(d_cmd.lease, 0).is_ok());

    // KV_LOADED releases prefill_lease but keeps decode_lease until FINISH_LEASE.
    router.on_kv_loaded(KvLoadedMsg {
        req_id: ReqId(1),
        ticket: d_cmd.load_ticket,
        handoff: Some(keel_engine_protocol::TransferId(d_cmd.lease.0)),
        ok: true,
        error: None,
    });
    assert!(
        router.cache_mut().grow(p_cmd.lease, 0).is_err(),
        "prefill lease must be released upon KV_LOADED"
    );
    assert!(
        router.cache_mut().grow(d_cmd.lease, 0).is_ok(),
        "decode lease must remain until FINISH_LEASE"
    );
    assert_eq!(router.active_count(), 1);

    router.on_finish_lease(FinishLeaseMsg {
        output_keys: Vec::new(),
        outputs: 0,
        req_id: ReqId(999),
        lease: d_cmd.lease,
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    assert!(
        router.cache_mut().grow(d_cmd.lease, 0).is_ok(),
        "a mismatched request id must not release another active request's lease"
    );
    assert_eq!(router.active_count(), 1);

    // FINISH_LEASE releases decode_lease and clears active state.
    router.on_finish_lease(FinishLeaseMsg {
        output_keys: Vec::new(),
        outputs: 0,
        req_id: ReqId(1),
        lease: d_cmd.lease,
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    assert!(router.cache_mut().grow(d_cmd.lease, 0).is_err());
    assert_eq!(router.active_count(), 0);
}

#[test]
fn prefill_node_down_during_transfer_to_decode_cancels_decode_and_fails_job() {
    let mut router = Router::new(post_prefill_policy(), RouterConfig::default());
    let caps = test_caps("test-model", 4);

    let p_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p-node".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "192.0.2.65:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let d_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "d-node".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "192.0.2.66:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("fast")),
                        ep_name: "d0".into(),
                        capabilities: caps,
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let p_replica = p_reg.replicas[0].replica_id;
    let d_replica = d_reg.replicas[0].replica_id;

    assert!(
        router
            .submit_job(make_job(1, "fast", vec![1; 6], vec![101]))
            .accepted
    );
    router.step();
    let p_cmd = match router.take_actions().pop().unwrap() {
        RouterAction::RunPrefill { cmd, .. } => cmd,
        other => panic!("unexpected {other:?}"),
    };
    router.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: ReqId(1),
            prefill_node: p_reg.node_id,
            prefill_replica: p_replica,
            prefill_lease: p_cmd.lease,
            first_token: 42,
            first_token_logprob: None,
            sealed_pages: 1,
            tail_pages: vec![(KindId(0), p_cmd.page_tables[0].1[1])],
            state_slots: vec![p_cmd.private_slots[0]],
            prompt_usage: PromptUsage::default(),
        },
        sealed: vec![(PageKey(101), Vec::new())],
        error: None,
    });
    router.step();
    let d_cmd = match router.take_actions().pop().unwrap() {
        RouterAction::StartDecode { cmd, .. } => cmd,
        other => panic!("unexpected {other:?}"),
    };
    assert_eq!(
        router
            .cluster()
            .replica(d_replica)
            .unwrap()
            .load
            .active_seqs,
        1
    );

    // Source Prefill node dies while D is pulling KV.
    router.on_node_down(p_reg.node_id);
    assert_eq!(
        router
            .cluster()
            .replica(d_replica)
            .unwrap()
            .load
            .active_seqs,
        0
    );

    let actions = router.take_actions();
    let mut saw_cancel_d = false;
    let mut saw_job_failed_503 = false;
    for a in actions {
        match a {
            RouterAction::CancelOnNode { node_id, msg }
                if node_id == d_reg.node_id && msg.req_id == ReqId(1) =>
            {
                saw_cancel_d = true;
            }
            RouterAction::JobFailed { msg, .. }
                if msg.req_id == ReqId(1) && msg.error.http_status() == 503 =>
            {
                saw_job_failed_503 = true;
            }
            _ => {}
        }
    }
    assert!(
        saw_cancel_d,
        "expected CancelOnNode sent to surviving decode node"
    );
    assert!(
        saw_job_failed_503,
        "expected JobFailed(503) sent to gateway"
    );

    router.on_finish_lease(FinishLeaseMsg {
        output_keys: Vec::new(),
        outputs: 0,
        req_id: ReqId(1),
        lease: d_cmd.lease,
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    assert_eq!(router.active_count(), 0);
}

#[test]
fn prefill_done_populates_prompt_usage_with_physical_and_logical_hits() {
    // The previous request left its cached prefix on D, so P must gather even short hits.
    let mut router = Router::new(
        post_prefill_policy(),
        RouterConfig {
            min_gather_tokens: 0,
            ..RouterConfig::default()
        },
    )
    .with_usage_policy(TestUsage::default());
    let caps = test_caps("test-model", 4);
    let reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "pd-node".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "192.0.2.81:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![
                    ReplicaRegistration::Managed(keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![32, 8],
                        exports: Vec::new(),
                    }),
                    ReplicaRegistration::Managed(keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("fast")),
                        ep_name: "d0".into(),
                        capabilities: caps,
                        slots_per_kind: vec![32, 8],
                        exports: Vec::new(),
                    }),
                ],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let p_replica = reg.replicas[0].replica_id;

    let run_one = |router: &mut Router<_>, req_id: u64, salt: Option<BillSalt>| -> PromptUsage {
        let mut job = make_job(req_id, "fast", vec![1; 9], vec![701, 702]);
        job.billing = salt
            .map(keel_router::BillingIdentity::Explicit)
            .unwrap_or_default();
        assert!(router.submit_job(job).accepted);
        router.step();
        let p_cmd = match router.take_actions().pop().unwrap() {
            RouterAction::RunPrefill { cmd, .. } => cmd,
            other => panic!("unexpected {other:?}"),
        };
        let unsealed_keys: Vec<_> = p_cmd.job.page_keys[p_cmd.matched_pages as usize..]
            .iter()
            .map(|&k| (k, Vec::new()))
            .collect();
        router.on_prefill_done(PrefillDoneMsg {
            handoff: HandoffDesc {
                req_id: ReqId(req_id),
                prefill_node: reg.node_id,
                prefill_replica: p_replica,
                prefill_lease: p_cmd.lease,
                first_token: 11,
                first_token_logprob: None,
                sealed_pages: 2,
                tail_pages: vec![(KindId(0), p_cmd.page_tables[0].1[2])],
                state_slots: vec![p_cmd.private_slots[0]],
                prompt_usage: PromptUsage::default(),
            },
            sealed: unsealed_keys,
            error: None,
        });
        router.step();
        let d_cmd = match router.take_actions().pop().unwrap() {
            RouterAction::StartDecode { cmd, .. } => cmd,
            other => panic!("unexpected {other:?}"),
        };
        let usage = d_cmd.handoff.prompt_usage;
        router.on_kv_loaded(KvLoadedMsg {
            req_id: ReqId(req_id),
            ticket: d_cmd.load_ticket,
            handoff: Some(keel_engine_protocol::TransferId(d_cmd.lease.0)),
            ok: true,
            error: None,
        });
        router.on_finish_lease(FinishLeaseMsg {
            output_keys: Vec::new(),
            outputs: 0,
            req_id: ReqId(req_id),
            lease: d_cmd.lease,
            error: None,
            physical_depth: 0,
            confirmed_tokens: 0,
        });
        usage
    };

    // First request with salt 1 misses and populates the cache.
    let u1 = run_one(&mut router, 1, Some(BillSalt(1)));
    assert_eq!(u1.physical_hit_pages, 0);
    assert_eq!(u1.history_tokens, Some(0));
    assert_eq!(u1.cached_tokens, 0);

    // Same salt gets both physical and logical hit (2 pages * 4 tokens = 8 cached tokens).
    let u2 = run_one(&mut router, 2, Some(BillSalt(1)));
    assert_eq!(u2.physical_hit_pages, 2);
    assert_eq!(u2.history_tokens, Some(8));
    assert_eq!(u2.cached_tokens, 8);

    // Different salt hits physically but not logically (billed cached_tokens stays 0).
    let u3 = run_one(&mut router, 3, Some(BillSalt(2)));
    assert_eq!(u3.physical_hit_pages, 2);
    assert_eq!(u3.history_tokens, Some(0));
    assert_eq!(u3.cached_tokens, 0);
    let groups = router.admin_cluster_status().cache_usage;
    assert_eq!(groups.len(), 1);
    let g = &groups[0];
    assert_eq!(g.model, "test-model");
    assert_eq!(g.tier, "fast");
    assert_eq!(g.domain.as_deref(), Some("team"));
    assert_eq!(
        (g.admitted, g.commits, g.completed, g.inflight),
        (3, 3, 3, 0)
    );
    assert_eq!((g.history_requests, g.prompt_tokens), (3, 27));
    assert_eq!(
        (g.physical_tokens, g.history_tokens, g.cached_tokens),
        (16, 8, 8)
    );
    assert_eq!(g.dropped_extensions, 0);
    assert_eq!(g.finishes, 3);
    for (p50, p99, peak) in [
        (g.stage_p50_ns, g.stage_p99_ns, g.stage_max_ns),
        (g.observe_p50_ns, g.observe_p99_ns, g.observe_max_ns),
        (g.commit_p50_ns, g.commit_p99_ns, g.commit_max_ns),
        (g.finish_p50_ns, g.finish_p99_ns, g.finish_max_ns),
    ] {
        assert!(p50 > 0 && p50 <= p99 && p99 >= peak);
    }
}

#[test]
fn heartbeat_ignores_dead_node_preserves_active_seqs_and_refreshes_free_kv_slots() {
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let caps = test_caps("test-model", 4);
    let reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p-node".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "192.0.2.97:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: Some(PreprocessWorkerInfo {
                    ep_name: "preprocess".into(),
                    models: vec!["test-model".into()],
                    cpu_cores: 8,
                    stash_capacity_bytes: 1 << 30,
                }),
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps,
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let rep_id = reg.replicas[0].replica_id;
    assert_eq!(
        router.cluster().replica(rep_id).unwrap().load.free_kv_slots,
        16
    );

    // Dispatch one 2-page job (+1 extra page = 3 slots allocated -> 13 free).
    assert!(
        router
            .submit_job(make_job(1, "default", vec![1; 8], vec![11, 12]))
            .accepted
    );
    router.step();
    let _ = router.take_actions();
    assert_eq!(
        router.cluster().replica(rep_id).unwrap().load.active_seqs,
        1
    );

    // Stale heartbeat reports active_seqs=0 and bogus free_kv_slots=999.
    router.apply_heartbeat(&NodeHeartbeatMsg {
        generation: 0,
        group_usage: Vec::new(),
        node_id: reg.node_id,
        preprocess: Some(PreprocessLoadReport {
            headroom: vec![],
            inflight: 2,
            queued_bytes: 1024,
            stash_used_bytes: 0,
            pressure: Default::default(),
        }),
        replicas: vec![ReplicaLoadReport {
            replica_id: rep_id,
            active_seqs: 0,
            queued_tokens: 320,
            active_kv_tokens: 0,
            free_kv_slots: 999,
            tpot_us: 777,
            decoded_tokens: 1234,
            healthy: true,
            draining: false,
            sched: Default::default(),
            ..Default::default()
        }],
        incarnation: keel_router::IncarnationId::default(),
        transfer_lanes: Default::default(),
    });
    let rep = router.cluster().replica(rep_id).unwrap();
    assert_eq!(
        rep.load.active_seqs, 1,
        "heartbeat must not overwrite active_seqs"
    );
    assert_eq!(rep.load.queued_tokens, 320);
    assert_eq!(rep.load.tpot_us, 777);
    assert_eq!(rep.load.decoded_tokens, 1234);
    assert_eq!(
        router.admin_cluster_status().nodes[0].replicas[0].decoded_tokens,
        1234
    );
    assert_eq!(
        rep.load.free_kv_slots, 13,
        "free_kv_slots must reflect ClusterCache::pool_available_min"
    );

    // Mark node down, then deliver a late heartbeat -> node must remain dead.
    router.on_node_down(reg.node_id);
    router.apply_heartbeat(&NodeHeartbeatMsg {
        generation: 0,
        group_usage: Vec::new(),
        node_id: reg.node_id,
        preprocess: Some(PreprocessLoadReport::default()),
        replicas: vec![ReplicaLoadReport {
            replica_id: rep_id,
            active_seqs: 0,
            queued_tokens: 0,
            active_kv_tokens: 0,
            free_kv_slots: 16,
            tpot_us: 0,
            healthy: true,
            draining: false,
            sched: Default::default(),
            ..Default::default()
        }],
        incarnation: keel_router::IncarnationId::default(),
        transfer_lanes: Default::default(),
    });
    assert!(!router.cluster().node(reg.node_id).unwrap().healthy);
    assert!(router.cluster().replica(rep_id).is_none());
    assert!(!router.resources().contains_key(&rep_id));
    assert_eq!(router.cluster().preprocess_workers().count(), 0);
}

#[test]
fn exhausted_prefill_and_grow_lease_trigger_reclaim() {
    // Part A: drive_prefill hitting Exhausted on a GPU workspace chained to HostPool emits ReclaimMove.
    let mut policy = default_policy();
    policy.prefill.extra_pages = 0;
    let mut router = Router::new(
        policy,
        RouterConfig {
            min_gather_tokens: 0,
            ..RouterConfig::default()
        },
    );
    let caps = test_caps("test-model", 4);
    let domain = CacheDomain::from_capabilities(&caps);
    let reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p-node".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "192.0.2.113:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: vec![HostPoolRegistration {
                    tier: CacheTier::HostLocal,
                    domain,
                    slots_per_kind: vec![(KindId(0), 16)],
                    exports: Vec::new(),
                    handoff_staging_slots: 0,
                    staging_exports: Vec::new(),
                    scope: keel_router::StorageScope::Local,
                }],
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps,
                        slots_per_kind: vec![4, 2],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let p_replica = reg.replicas[0].replica_id;
    let host_rid = reg.host_pools[0].1[0].1;

    // Fill all 4 GPU slots, seal, and unpin.
    assert!(
        router
            .submit_job(make_job(1, "default", vec![1; 16], vec![1, 2, 3, 4]))
            .accepted
    );
    router.step();
    let cmd1 = match router.take_actions().pop().unwrap() {
        RouterAction::RunPrefill { cmd, .. } => cmd,
        other => panic!("unexpected {other:?}"),
    };
    router.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: ReqId(1),
            prefill_node: reg.node_id,
            prefill_replica: p_replica,
            prefill_lease: cmd1.lease,
            first_token: 1,
            first_token_logprob: None,
            sealed_pages: 4,
            tail_pages: Vec::new(),
            state_slots: Vec::new(),
            prompt_usage: PromptUsage::default(),
        },
        sealed: vec![
            (PageKey(1), Vec::new()),
            (PageKey(2), Vec::new()),
            (PageKey(3), Vec::new()),
            (PageKey(4), Vec::new()),
        ],
        error: None,
    });
    router.cancel_job(ReqId(1));
    let _ = router.take_actions();

    // Submit a new job needing 2 slots -> Exhausted -> drive_prefill must trigger ReclaimMove!
    assert!(
        router
            .submit_job(make_job(2, "default", vec![2; 8], vec![5, 6]))
            .accepted
    );
    router.step();
    let reclaim_moves: Vec<_> = router
        .take_actions()
        .into_iter()
        .filter_map(|a| match a {
            RouterAction::ReclaimMove { cmd, .. } => Some(cmd),
            _ => None,
        })
        .collect();
    assert!(
        !reclaim_moves.is_empty()
            && reclaim_moves
                .iter()
                .flat_map(|c| &c.copies)
                .any(|c| c.dst.region == host_rid),
        "expected Exhausted drive_prefill to trigger eviction to HostPool"
    );

    // Part B: on_grow_lease hitting Exhausted on a chained pool triggers ReclaimMove.
    for cmd in reclaim_moves {
        router.on_reclaim_done(keel_router::wire::ReclaimDoneMsg {
            ticket: cmd.ticket,
            ok: true,
        });
    }
    router.step();
    let cmd2 = match router.take_actions().pop().unwrap() {
        RouterAction::RunPrefill { cmd, .. } => cmd,
        other => panic!("unexpected {other:?}"),
    };
    router.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: ReqId(2),
            prefill_node: reg.node_id,
            prefill_replica: p_replica,
            prefill_lease: cmd2.lease,
            first_token: 1,
            first_token_logprob: None,
            sealed_pages: 2,
            tail_pages: Vec::new(),
            state_slots: Vec::new(),
            prompt_usage: PromptUsage::default(),
        },
        sealed: vec![(PageKey(5), Vec::new()), (PageKey(6), Vec::new())],
        error: None,
    });
    router.cancel_job(ReqId(2));
    let _ = router.take_actions();

    assert!(
        router
            .submit_job(make_job(3, "default", vec![3; 8], vec![7, 8]))
            .accepted
    );
    router.step();
    let cmd3 = match router.take_actions().pop().unwrap() {
        RouterAction::RunPrefill { cmd, .. } => cmd,
        other => panic!("unexpected {other:?}"),
    };
    let reply = router.on_grow_lease(GrowLeaseReq {
        req_id: ReqId(3),
        lease: cmd3.lease,
        first_page: cmd3.page_tables[0].1.len() as u32,
        additional_pages: 2,
    });
    assert!(reply.exhausted);
    let grow_reclaims: Vec<_> = router
        .take_actions()
        .into_iter()
        .filter_map(|a| match a {
            RouterAction::ReclaimMove { cmd, .. } => Some(cmd),
            _ => None,
        })
        .collect();
    assert!(
        !grow_reclaims.is_empty(),
        "expected Exhausted on_grow_lease to emit ReclaimMove"
    );
}

#[test]
fn router_endpoint_drop_media_uses_worker_ep_and_rolls_back_failed_region_exports() {
    let link = Link::new(LinkConfig {
        name: "ctrl-test".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    router_ep.watch(Watch::All);
    let mut node_p_ep = link.endpoint("node-p", EndpointOpts::default()).unwrap();
    let mut node_d_ep = link.endpoint("node-d", EndpointOpts::default()).unwrap();
    let mut pp_ep = link.endpoint("pp-direct", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();

    let mut router_svc = RouterEndpoint::new(
        Router::new(post_prefill_policy(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );

    // Part A: DropMedia routes directly using MediaBlobRef.worker_ep without preprocess_ep_names.
    let mut media_job = make_job(50, "fast", vec![1, 2, 3, 4], vec![500]);
    media_job.media_blobs.push(MediaBlobRef {
        worker_proc: "ctrl-test".into(),
        worker_ep: "pp-direct".into(),
        worker_link_addr: None,
        blob_id: 42,
        media_id: [1u8; 16],
        compressed_bytes: 128,
        target_width: 224,
        target_height: 224,
        grid_h: 1,
        grid_w: 1,
    });
    assert!(router_svc.router_mut().submit_job(media_job).accepted);
    router_svc.router_mut().cancel_job(ReqId(50));
    router_svc.poll();
    link.poll();
    let drop_msg = match pp_ep.poll().expect("DROP_MEDIA delivered to worker_ep") {
        Incoming::Message(env) => env.take(&DROP_MEDIA).unwrap(),
        other => panic!("unexpected {other:?}"),
    };
    assert_eq!(drop_msg.req_id, ReqId(50));
    assert_eq!(drop_msg.blob_ids, vec![42]);

    // Part B: Failed send of StartDecode rolls back node_known_regions so next dispatch re-exports.
    let caps = test_caps("test-model", 4);
    let p_export = RegionExport {
        mapping_generation: 0,
        incarnation: 1,
        generation: 1,
        region: RegionId(0),
        node: NodeId(0),
        kind: KindId(0),
        rank: 0,
        slots: 16,
        parts: vec![PartWire {
            base: 0,
            stride: 1024,
            len: 1024,
        }],
        sharding: Vec::new(),
        transport_desc: vec![0xDE, 0xAD, 0xBE, 0xEF],
    };
    let p_call = node_p_ep
        .call(
            router_addr,
            &REGISTER_NODE,
            RegisterNodeReq {
                proc_name: "ctrl-test".into(),
                control_ep: "node-p".into(),
                link_addr: None,
                transport_peer_addr: "loopback:p".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![16, 4],
                        exports: vec![p_export],
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            CallOpts::default(),
        )
        .unwrap();
    let d_call = node_d_ep
        .call(
            router_addr,
            &REGISTER_NODE,
            RegisterNodeReq {
                proc_name: "ctrl-test".into(),
                control_ep: "node-d".into(),
                link_addr: None,
                transport_peer_addr: "loopback:d".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("fast")),
                        ep_name: "d0".into(),
                        capabilities: caps,
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            CallOpts::default(),
        )
        .unwrap();
    link.poll();
    router_svc.poll();
    link.poll();

    let p_reply = match node_p_ep.poll().expect("p reg reply") {
        Incoming::Reply { call, result } => {
            assert_eq!(call, p_call);
            result.unwrap().take(&REGISTER_NODE).unwrap()
        }
        other => panic!("unexpected {other:?}"),
    };
    let _d_reply = match node_d_ep.poll().expect("d reg reply") {
        Incoming::Reply { call, result } => {
            assert_eq!(call, d_call);
            result.unwrap().take(&REGISTER_NODE).unwrap()
        }
        other => panic!("unexpected {other:?}"),
    };

    // Run req 1 through Prefill.
    assert!(
        router_svc
            .router_mut()
            .submit_job(make_job(1, "fast", vec![1; 6], vec![801]))
            .accepted
    );
    router_svc.poll();
    link.poll();
    let p_cmd1 = match node_p_ep.poll().expect("p_cmd1") {
        Incoming::Message(env) => env.take(&RUN_PREFILL).unwrap(),
        other => panic!("unexpected {other:?}"),
    };

    // Close node_d_ep so sending StartDecode fails with NoEndpoint -> triggers rollback.
    drop(node_d_ep);
    router_svc.router_mut().on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: ReqId(1),
            prefill_node: p_reply.node_id,
            prefill_replica: p_cmd1.replica_id,
            prefill_lease: p_cmd1.lease,
            first_token: 1,
            first_token_logprob: None,
            sealed_pages: 1,
            tail_pages: vec![(KindId(0), p_cmd1.page_tables[0].1[1])],
            state_slots: vec![p_cmd1.private_slots[0]],
            prompt_usage: PromptUsage::default(),
        },
        sealed: vec![(PageKey(801), Vec::new())],
        error: None,
    });
    router_svc.poll();
    assert_eq!(router_svc.pending_actions_len(), 0);

    // Recreate node-d endpoint and send req 2 -> StartDecode must still include p_export!
    let mut node_d_ep = link.endpoint("node-d", EndpointOpts::default()).unwrap();
    assert!(
        router_svc
            .router_mut()
            .submit_job(make_job(2, "fast", vec![2; 6], vec![802]))
            .accepted
    );
    router_svc.poll();
    link.poll();
    let p_cmd2 = match node_p_ep.poll().expect("p_cmd2") {
        Incoming::Message(env) => env.take(&RUN_PREFILL).unwrap(),
        other => panic!("unexpected {other:?}"),
    };
    router_svc.router_mut().on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: ReqId(2),
            prefill_node: p_reply.node_id,
            prefill_replica: p_cmd2.replica_id,
            prefill_lease: p_cmd2.lease,
            first_token: 2,
            first_token_logprob: None,
            sealed_pages: 1,
            tail_pages: vec![(KindId(0), p_cmd2.page_tables[0].1[1])],
            state_slots: vec![p_cmd2.private_slots[0]],
            prompt_usage: PromptUsage::default(),
        },
        sealed: vec![(PageKey(802), Vec::new())],
        error: None,
    });
    router_svc.poll();
    link.poll();
    let d_cmd2 = match node_d_ep.poll().expect("d_cmd2") {
        Incoming::Message(env) => env.take(&START_DECODE).unwrap(),
        other => panic!("unexpected {other:?}"),
    };
    assert!(
        !d_cmd2.region_exports.is_empty(),
        "rolled-back region_exports must be resent on subsequent dispatch"
    );
}

#[test]
fn trim_salt_rpc_and_draining_heartbeat_exclude_replica_from_dispatch() {
    let link = Link::new(LinkConfig {
        name: "trim-drain-node".into(),
        ..Default::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let mut admin_ep = link.endpoint("admin", EndpointOpts::default()).unwrap();

    let mut router = Router::new(default_policy(), RouterConfig::default())
        .with_usage_policy(TestUsage::default());
    let caps = test_caps("test-model", 4);
    let reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p1".into(),
                control_ep: "ctrl".into(),
                link_addr: None,
                transport_peer_addr: "loopback:p1".into(),
                host_mem_bytes: 0,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p1-rep".into(),
                        capabilities: caps,
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let rep_id = reg.replicas[0].replica_id;
    assert_eq!(router.cluster().prefill_replicas().count(), 1);

    // Run one job with BillSalt(42) and seal 1 page so salt coverage exists.
    let mut job = make_job(1, "fast", vec![1, 2, 3, 4], vec![901]);
    job.billing = keel_router::BillingIdentity::Explicit(BillSalt(42));
    assert!(router.submit_job(job).accepted);
    router.step();
    let actions = router.take_actions();
    let lease = match &actions[0] {
        RouterAction::RunPrefill { cmd, .. } => cmd.lease,
        other => panic!("expected RunPrefill, got {other:?}"),
    };
    router.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: ReqId(1),
            prefill_node: reg.node_id,
            prefill_replica: rep_id,
            prefill_lease: lease,
            first_token: 9,
            first_token_logprob: None,
            sealed_pages: 1,
            tail_pages: Vec::new(),
            state_slots: Vec::new(),
            prompt_usage: PromptUsage::default(),
        },
        sealed: vec![(PageKey(901), Vec::new())],
        error: None,
    });
    router.cancel_job(ReqId(1));
    router.take_actions();

    // Mark replica draining via heartbeat -> excluded from prefill_replicas immediately.
    router.apply_heartbeat(&NodeHeartbeatMsg {
        generation: 0,
        group_usage: Vec::new(),
        node_id: reg.node_id,
        preprocess: None,
        replicas: vec![ReplicaLoadReport {
            replica_id: rep_id,
            active_seqs: 0,
            queued_tokens: 0,
            active_kv_tokens: 0,
            free_kv_slots: 16,
            tpot_us: 0,
            healthy: true,
            draining: true,
            sched: Default::default(),
            ..Default::default()
        }],
        incarnation: keel_router::IncarnationId::default(),
        transfer_lanes: Default::default(),
    });
    assert_eq!(router.cluster().prefill_replicas().count(), 0);
    assert!(router.cluster().replica(rep_id).unwrap().draining);

    // Call TRIM_SALT over RouterEndpoint and verify BillSalt(42) record is evicted.
    let mut router_svc = RouterEndpoint::new(router, link.clone(), router_ep);
    let call_id = admin_ep
        .call(
            router_addr,
            &TRIM_SALT,
            TrimSaltReq {
                salt: BillSalt(42),
                max_records: 0,
                max_pages: 0,
                ttl_ms: None,
            },
            CallOpts::default(),
        )
        .unwrap();

    let mut reply = None;
    for _ in 0..50 {
        link.poll();
        router_svc.poll();
        while let Some(ev) = admin_ep.poll() {
            if let Incoming::Reply { call, result } = ev
                && call == call_id
            {
                reply = Some(result.unwrap().take(&TRIM_SALT).unwrap());
            }
        }
        if reply.is_some() {
            break;
        }
    }
    let reply = reply.expect("TRIM_SALT reply");
    assert!(
        reply.records >= 1,
        "expected trimmed salt record: {reply:?}"
    );
    assert!(reply.pages >= 1, "expected trimmed salt pages: {reply:?}");
}

#[test]
fn multi_kind_pool_occupancies_does_not_wipe_cache_when_small_kind_is_free() {
    let mut policy = default_policy();
    policy.prefill.extra_pages = 0;
    policy.cache.low_free_percent = 15;
    policy.cache.target_free_percent = 25;
    let mut router = Router::new(policy, RouterConfig::default());

    let caps = test_caps("test-model", 4);
    let domain = CacheDomain::from_capabilities(&caps);
    let reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p-multi-kind".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "loopback:p-mk".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps,
                        // 100 EveryPage slots + 8 Handoff slots: 8 < 15% of 108, must use per-kind quota.
                        slots_per_kind: vec![100, 8],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let p_replica = reg.replicas[0].replica_id;
    let ws_pool = reg.replicas[0].workspace().unwrap().workspace_pool;

    // Seal 4 pages (96% free on Kind 0, 100% free on Kind 1 after unpin).
    let job = make_job(1, "default", vec![1; 16], vec![11, 12, 13, 14]);
    assert!(router.submit_job(job).accepted);
    router.step();
    let cmd = match router.take_actions().pop().unwrap() {
        RouterAction::RunPrefill { cmd, .. } => cmd,
        other => panic!("expected RunPrefill, got {other:?}"),
    };
    router.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: ReqId(1),
            prefill_node: reg.node_id,
            prefill_replica: p_replica,
            prefill_lease: cmd.lease,
            first_token: 1,
            first_token_logprob: None,
            sealed_pages: 4,
            tail_pages: Vec::new(),
            state_slots: Vec::new(),
            prompt_usage: PromptUsage::default(),
        },
        sealed: vec![
            (PageKey(11), Vec::new()),
            (PageKey(12), Vec::new()),
            (PageKey(13), Vec::new()),
            (PageKey(14), Vec::new()),
        ],
        error: None,
    });
    router.cancel_job(ReqId(1));
    router.take_actions();

    let occs = router.cache().pool_occupancies();
    let k0 = occs
        .iter()
        .find(|o| o.pool == ws_pool && o.kind == KindId(0))
        .unwrap();
    let k1 = occs
        .iter()
        .find(|o| o.pool == ws_pool && o.kind == KindId(1))
        .unwrap();
    assert_eq!(k0.quota, 100);
    assert_eq!(k0.available, 96);
    assert_eq!(k0.used, 4);
    assert_eq!(k1.quota, 8);
    assert_eq!(k1.available, 8);
    assert_eq!(k1.used, 0);

    // Maintenance must NOT evict the cached pages because both kinds are well above watermark.
    router.drive_cache_maintenance();
    assert_eq!(
        router
            .cache()
            .query_prefix(
                &domain,
                &[PageKey(11), PageKey(12), PageKey(13), PageKey(14)],
                &[],
                None
            )
            .usable_pages,
        4
    );
}

#[test]
fn register_node_preserves_host_pools_order_and_retires_stale_incarnation() {
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let caps = test_caps("test-model", 4);
    let domain = CacheDomain::from_capabilities(&caps);

    // Register LocalWarm at index 0 and ClusterCold at index 1; reply must keep original indices
    // while still wiring LocalWarm -> ClusterCold.
    let reg1 = router
        .register_node(
            RegisterNodeReq {
                proc_name: "host-order".into(),
                control_ep: "node".into(),
                link_addr: Some("tcp:192.0.2.10:7000".into()),
                transport_peer_addr: "192.0.2.10:9000".into(),
                host_mem_bytes: 128 << 30,
                preprocess: Some(PreprocessWorkerInfo {
                    ep_name: "pp".into(),
                    models: vec!["test-model".into()],
                    cpu_cores: 16,
                    stash_capacity_bytes: 1 << 30,
                }),
                frontier_pools: Vec::new(),
                host_pools: vec![
                    HostPoolRegistration {
                        tier: CacheTier::HostLocal,
                        domain: domain.clone(),
                        slots_per_kind: vec![(KindId(0), 16)],
                        exports: Vec::new(),
                        handoff_staging_slots: 0,
                        staging_exports: Vec::new(),
                        scope: keel_router::StorageScope::Local,
                    },
                    HostPoolRegistration {
                        tier: CacheTier::HostPool,
                        domain: domain.clone(),
                        slots_per_kind: vec![(KindId(0), 64)],
                        exports: Vec::new(),
                        handoff_staging_slots: 0,
                        staging_exports: Vec::new(),
                        scope: keel_router::StorageScope::Local,
                    },
                ],
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();

    assert_eq!(reg1.host_pools.len(), 2);
    let (warm_pool, ref warm_regions) = reg1.host_pools[0];
    let (cold_pool, ref cold_regions) = reg1.host_pools[1];
    assert_eq!(
        router.cluster().region(warm_regions[0].1).unwrap().tier,
        CacheTier::HostLocal
    );
    assert_eq!(
        router.cluster().region(warm_regions[0].1).unwrap().slots,
        16
    );
    assert_eq!(
        router.cluster().region(cold_regions[0].1).unwrap().tier,
        CacheTier::HostPool
    );
    assert_eq!(
        router.cluster().region(cold_regions[0].1).unwrap().slots,
        64
    );
    assert_eq!(router.cache().pool_next(warm_pool), Some(cold_pool));
    assert_eq!(router.cache().pool_next(cold_pool), None);

    // LOCATE_PREPROCESS returns advertised link_addr.
    let loc = router
        .locate_preprocess(&LocatePreprocessReq {
            tier: Default::default(),
            model_id: Some("test-model".into()),
            body_bytes: 512,
            has_media_hint: false,
            affinity_key: None,
            gateway_proc: "gw".into(),
        })
        .expect("locate");
    assert_eq!(loc.worker_link_addr.as_deref(), Some("tcp:192.0.2.10:7000"));

    // Reconnecting with the same (proc_name, control_ep) must retire the old incarnation first.
    let reg2 = router
        .register_node(
            RegisterNodeReq {
                proc_name: "host-order".into(),
                control_ep: "node".into(),
                link_addr: Some("tcp:192.0.2.10:7001".into()),
                transport_peer_addr: "192.0.2.10:9001".into(),
                host_mem_bytes: 128 << 30,
                preprocess: Some(PreprocessWorkerInfo {
                    ep_name: "pp".into(),
                    models: vec!["test-model".into()],
                    cpu_cores: 16,
                    stash_capacity_bytes: 1 << 30,
                }),
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps,
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    assert_ne!(reg2.node_id, reg1.node_id);
    assert!(!router.cluster().node(reg1.node_id).unwrap().healthy);
    assert!(router.cluster().node(reg2.node_id).unwrap().healthy);
    assert_eq!(router.cluster().prefill_replicas().count(), 1);
    assert_eq!(router.cluster().preprocess_workers().count(), 1);
}

#[test]
fn downstream_cold_pool_node_down_unlinks_and_rechains_upstream() {
    let mut policy = default_policy();
    policy.prefill.extra_pages = 0;
    let mut router = Router::new(
        policy,
        RouterConfig {
            min_gather_tokens: 0,
            ..RouterConfig::default()
        },
    );
    let caps = test_caps("test-model", 4);
    let domain = CacheDomain::from_capabilities(&caps);

    // Cold node A (will die) and Cold node B (backup).
    let cold_a = router
        .register_node(
            RegisterNodeReq {
                proc_name: "cold-a".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.17:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: vec![HostPoolRegistration {
                    tier: CacheTier::HostPool,
                    domain: domain.clone(),
                    slots_per_kind: vec![(KindId(0), 8)],
                    exports: Vec::new(),
                    handoff_staging_slots: 0,
                    staging_exports: Vec::new(),
                    scope: keel_router::StorageScope::Local,
                }],
                replicas: Vec::new(),
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let cold_a_pool = cold_a.host_pools[0].0;

    // Prefill node with LocalWarm -> cold_a_pool.
    let p_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p-node".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.18:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: vec![HostPoolRegistration {
                    tier: CacheTier::HostLocal,
                    domain: domain.clone(),
                    slots_per_kind: vec![(KindId(0), 4)],
                    exports: Vec::new(),
                    handoff_staging_slots: 0,
                    staging_exports: Vec::new(),
                    scope: keel_router::StorageScope::Local,
                }],
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps,
                        slots_per_kind: vec![4, 2],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let warm_pool = p_reg.host_pools[0].0;
    assert_eq!(router.cache().pool_next(warm_pool), Some(cold_a_pool));

    // When cold_a dies with no other ClusterCold, warm_pool must unlink to None so it can evict.
    router.on_node_down(cold_a.node_id);
    assert_eq!(router.cache().pool_next(warm_pool), None);

    // Registering a new ClusterCold later must re-chain warm_pool -> cold_b_pool.
    let cold_b = router
        .register_node(
            RegisterNodeReq {
                proc_name: "cold-b".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.19:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: vec![HostPoolRegistration {
                    tier: CacheTier::HostPool,
                    domain: domain.clone(),
                    slots_per_kind: vec![(KindId(0), 8)],
                    exports: Vec::new(),
                    handoff_staging_slots: 0,
                    staging_exports: Vec::new(),
                    scope: keel_router::StorageScope::Local,
                }],
                replicas: Vec::new(),
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let cold_b_pool = cold_b.host_pools[0].0;
    assert_eq!(router.cache().pool_next(warm_pool), Some(cold_b_pool));

    // Register cold_c as a live fallback, then kill cold_b -> warm_pool must immediately re-chain to cold_c!
    let cold_c = router
        .register_node(
            RegisterNodeReq {
                proc_name: "cold-c".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.20:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: vec![HostPoolRegistration {
                    tier: CacheTier::HostPool,
                    domain: domain.clone(),
                    slots_per_kind: vec![(KindId(0), 8)],
                    exports: Vec::new(),
                    handoff_staging_slots: 0,
                    staging_exports: Vec::new(),
                    scope: keel_router::StorageScope::Local,
                }],
                replicas: Vec::new(),
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let cold_c_pool = cold_c.host_pools[0].0;
    router.on_node_down(cold_b.node_id);
    assert_eq!(router.cache().pool_next(warm_pool), Some(cold_c_pool));

    // Multi-node ClusterCold region ownership: each contributor owns only its own regions.
    let contrib1 = router
        .register_node(
            RegisterNodeReq {
                proc_name: "contrib-1".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.21:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: Vec::new(),
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let contrib2 = router
        .register_node(
            RegisterNodeReq {
                proc_name: "contrib-2".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.22:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: Vec::new(),
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let (multi_cold, assigned) = router
        .register_pooled_tier(
            CacheTier::HostPool,
            domain,
            vec![
                (contrib1.node_id, vec![(KindId(0), 4)], Vec::new()),
                (contrib2.node_id, vec![(KindId(0), 4)], Vec::new()),
            ],
        )
        .unwrap();
    let r1 = assigned
        .iter()
        .find(|(n, _, _)| *n == contrib1.node_id)
        .unwrap()
        .2;
    let r2 = assigned
        .iter()
        .find(|(n, _, _)| *n == contrib2.node_id)
        .unwrap()
        .2;
    assert!(
        router
            .cluster()
            .node(contrib1.node_id)
            .unwrap()
            .region_ids
            .contains(&r1)
    );
    assert!(
        !router
            .cluster()
            .node(contrib1.node_id)
            .unwrap()
            .region_ids
            .contains(&r2)
    );
    assert!(
        router
            .cluster()
            .node(contrib2.node_id)
            .unwrap()
            .region_ids
            .contains(&r2)
    );
    assert_eq!(
        router.cache().pool_kind_quota(multi_cold, KindId(0)),
        Some(8)
    );

    // Killing contrib1 leaves contrib2's 4 slots alive.
    router.on_node_down(contrib1.node_id);
    assert_eq!(
        router.cache().pool_kind_quota(multi_cold, KindId(0)),
        Some(4)
    );
}

#[test]
fn cancel_during_offloading_defers_release_until_handoff_offloaded() {
    let mut policy = default_policy();
    policy.prefill.extra_pages = 0;
    policy.decode.offload_wait_threshold = Duration::ZERO;
    let mut router = Router::new(policy, RouterConfig::default());
    let caps = test_caps("test-model", 2);
    let domain = CacheDomain::from_capabilities(&caps);

    // Prefill node with staging slots; no Decode replicas so waiting job triggers OffloadHandoff.
    let p_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p-offload".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.33:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: vec![HostPoolRegistration {
                    tier: CacheTier::HostLocal,
                    domain: domain.clone(),
                    slots_per_kind: vec![(KindId(0), 8)],
                    exports: Vec::new(),
                    handoff_staging_slots: 2,
                    staging_exports: Vec::new(),
                    scope: keel_router::StorageScope::Local,
                }],
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps,
                        slots_per_kind: vec![8, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let p_replica = p_reg.replicas[0].replica_id;
    assert_eq!(
        router
            .cluster()
            .staging_free_slots_for_domain(p_reg.node_id, &domain),
        2
    );

    assert!(
        router
            .submit_job(make_job(1, "fast", vec![1; 6], vec![101]))
            .accepted
    );
    router.step();
    let p_cmd = match router.take_actions().pop().unwrap() {
        RouterAction::RunPrefill { cmd, .. } => cmd,
        other => panic!("expected RunPrefill, got {other:?}"),
    };
    router.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: ReqId(1),
            prefill_node: p_reg.node_id,
            prefill_replica: p_replica,
            prefill_lease: p_cmd.lease,
            first_token: 9,
            first_token_logprob: None,
            sealed_pages: 1,
            tail_pages: vec![(KindId(0), p_cmd.page_tables[0].1[1])],
            state_slots: vec![p_cmd.private_slots[0]],
            prompt_usage: PromptUsage::default(),
        },
        sealed: vec![(PageKey(101), Vec::new())],
        error: None,
    });

    // Step triggers OffloadHandoff (no Decode replicas available -> Wait { offload_p_to_host: true }).
    router.step();
    let offload_cmd = router
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::OffloadHandoff { cmd, .. } => Some(cmd),
            _ => None,
        })
        .expect("OffloadHandoff");
    assert_eq!(router.cluster().staging_free_slots(p_reg.node_id), 1);

    // Cancel while Offloading: must keep both prefill_lease and staging slot pinned until DMA finishes!
    router.cancel_job(ReqId(1));
    assert_eq!(router.decode_queue_len(), 0);
    assert!(
        router.cache_mut().grow(p_cmd.lease, 0).is_ok(),
        "prefill lease must stay pinned during in-flight offload DMA"
    );
    assert_eq!(
        router.cluster().staging_free_slots(p_reg.node_id),
        1,
        "staging slot must stay pinned during in-flight offload DMA"
    );

    // Once HandoffOffloaded arrives, both prefill_lease and staging slot are released cleanly.
    router.on_handoff_offloaded(HandoffOffloadedMsg {
        req_id: ReqId(1),
        ticket: offload_cmd.ticket,
        ok: true,
    });
    assert!(router.cache_mut().grow(p_cmd.lease, 0).is_err());
    assert_eq!(router.cluster().staging_free_slots(p_reg.node_id), 2);
    assert_eq!(router.active_count(), 0);
}

#[test]
fn decode_dispatch_fails_job_if_sealed_pages_evicted_after_offload() {
    let mut policy = default_policy();
    policy.prefill.extra_pages = 0;
    policy.decode.offload_wait_threshold = Duration::ZERO;
    let mut router = Router::new(policy, RouterConfig::default());
    let caps = test_caps("test-model", 2);
    let domain = CacheDomain::from_capabilities(&caps);

    // Prefill node with staging slots (no LocalWarm/ClusterCold so GPU is a leaf pool).
    let p_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p-evict".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.177:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: vec![HostPoolRegistration {
                    tier: CacheTier::HostLocal,
                    domain: domain.clone(),
                    slots_per_kind: vec![(KindId(0), 2)],
                    exports: Vec::new(),
                    handoff_staging_slots: 2,
                    staging_exports: Vec::new(),
                    scope: keel_router::StorageScope::Local,
                }],
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![4, 2],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let p_replica = p_reg.replicas[0].replica_id;
    let gpu_pool = p_reg.replicas[0].workspace().unwrap().workspace_pool;
    let warm_pool = p_reg.host_pools[0].0;

    // Submit req 1 with 1 sealed page + tail, finish Prefill, offload to staging.
    assert!(
        router
            .submit_job(make_job(1, "fast", vec![1; 6], vec![501]))
            .accepted
    );
    router.step();
    let p_cmd = match router.take_actions().pop().unwrap() {
        RouterAction::RunPrefill { cmd, .. } => cmd,
        other => panic!("expected RunPrefill, got {other:?}"),
    };
    router.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: ReqId(1),
            prefill_node: p_reg.node_id,
            prefill_replica: p_replica,
            prefill_lease: p_cmd.lease,
            first_token: 9,
            first_token_logprob: None,
            sealed_pages: 1,
            tail_pages: vec![(KindId(0), p_cmd.page_tables[0].1[1])],
            state_slots: vec![p_cmd.private_slots[0]],
            prompt_usage: PromptUsage::default(),
        },
        sealed: vec![(PageKey(501), Vec::new())],
        error: None,
    });
    router.step();
    let off = router
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::OffloadHandoff { cmd, .. } => Some(cmd),
            _ => None,
        })
        .expect("OffloadHandoff");
    router.on_handoff_offloaded(HandoffOffloadedMsg {
        req_id: ReqId(1),
        ticket: off.ticket,
        ok: true,
    });

    // Aggressive reclaim must NOT evict page 501 while offloaded because on_handoff_offloaded
    // pins the sealed prefix before releasing prefill_lease.
    router.drive_reclaim_chain(
        ReclaimPlan {
            pool: gpu_pool,
            kind: KindId(0),
            target_free: 4,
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
    router.drive_reclaim_chain(
        ReclaimPlan {
            pool: warm_pool,
            kind: KindId(0),
            target_free: 2,
            max_nodes: 8,
        },
        0,
    );
    router.take_actions();
    assert_eq!(
        router
            .cache()
            .query_prefix(&domain, &[PageKey(501)], &[], None)
            .usable_pages,
        1,
        "PinId must shield offloaded sealed pages from reclaim eviction"
    );

    // Simulate physical backing region loss breaking the pin so page 501 is no longer cached.
    router
        .cache_mut()
        .fail_regions(&[p_reg.replicas[0].workspace().unwrap().workspace_regions[0]]);
    assert_eq!(
        router
            .cache()
            .query_prefix(&domain, &[PageKey(501)], &[], None)
            .usable_pages,
        0
    );

    // Now a Decode replica arrives -> try_dispatch_decode sees matched_pages (0) < sealed_pages (1),
    // releases staging & decode lease, and emits JobFailed(kv_evicted_before_decode).
    let d_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "d-late".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.178:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("fast")),
                        ep_name: "d0".into(),
                        capabilities: caps,
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    router.step();
    let actions = router.take_actions();
    assert!(
        actions
            .iter()
            .any(|a| matches!(a, RouterAction::JobFailed { msg, .. } if msg.req_id == ReqId(1))),
        "expected JobFailed when sealed KV evicted before decode: {actions:?}"
    );
    assert!(
        !actions
            .iter()
            .any(|a| matches!(a, RouterAction::StartDecode { .. })),
        "must not dispatch StartDecode with missing sealed pages"
    );
    assert_eq!(router.cluster().staging_free_slots(p_reg.node_id), 2);
    assert_eq!(
        router
            .cache()
            .pool_available_min(d_reg.replicas[0].workspace().unwrap().workspace_pool),
        Some(16)
    );
}

#[test]
fn load_ticket_cleanup_notifies_shared_waiters_on_cancel_and_failure() {
    let mut policy = default_policy();
    policy.prefill.extra_pages = 0;
    let mut router = Router::new(
        policy,
        RouterConfig {
            min_gather_tokens: 0,
            ..RouterConfig::default()
        },
    );
    let caps = test_caps("test-model", 4);

    // Node 1 seeds page 9001 into its GPU workspace.
    let n1 = router
        .register_node(
            RegisterNodeReq {
                proc_name: "n1".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.49:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p1".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![8, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    assert!(
        router
            .submit_job(make_job(1, "fast", vec![1; 4], vec![9001]))
            .accepted
    );
    router.step();
    let seed_cmd = match router.take_actions().pop().unwrap() {
        RouterAction::RunPrefill { cmd, .. } => cmd,
        other => panic!("expected RunPrefill, got {other:?}"),
    };
    router.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: ReqId(1),
            prefill_node: n1.node_id,
            prefill_replica: seed_cmd.replica_id,
            prefill_lease: seed_cmd.lease,
            first_token: 1,
            first_token_logprob: None,
            sealed_pages: 1,
            tail_pages: Vec::new(),
            state_slots: Vec::new(),
            prompt_usage: PromptUsage::default(),
        },
        sealed: vec![(PageKey(9001), Vec::new())],
        error: None,
    });
    router.cancel_job(ReqId(1));
    router.take_actions();

    // Mark n1 draining so both req 2 and req 3 route to n2 and share the remote fill of page 9001!
    router.apply_heartbeat(&NodeHeartbeatMsg {
        generation: 0,
        group_usage: Vec::new(),
        node_id: n1.node_id,
        preprocess: None,
        replicas: vec![ReplicaLoadReport {
            replica_id: n1.replicas[0].replica_id,
            active_seqs: 0,
            queued_tokens: 0,
            active_kv_tokens: 0,
            free_kv_slots: 8,
            tpot_us: 0,
            healthy: true,
            draining: true,
            sched: Default::default(),
            ..Default::default()
        }],
        incarnation: keel_router::IncarnationId::default(),
        transfer_lanes: Default::default(),
    });
    let n2 = router
        .register_node(
            RegisterNodeReq {
                proc_name: "n2".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.50:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p2".into(),
                        capabilities: caps,
                        slots_per_kind: vec![8, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();

    assert!(
        router
            .submit_job(make_job(2, "fast", vec![1; 4], vec![9001]))
            .accepted
    );
    assert!(
        router
            .submit_job(make_job(3, "fast", vec![1; 4], vec![9001]))
            .accepted
    );
    router.step();
    let cmds: Vec<_> = router
        .take_actions()
        .into_iter()
        .filter_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } => Some(cmd),
            _ => None,
        })
        .collect();
    assert_eq!(cmds.len(), 2);
    let owner = cmds
        .iter()
        .find(|c| c.load_ticket.is_some())
        .expect("owner with load_ticket");
    let waiter = cmds
        .iter()
        .find(|c| !c.shared_tickets.is_empty())
        .expect("shared waiter");
    let ticket = owner.load_ticket.unwrap();
    assert_eq!(waiter.shared_tickets, vec![ticket]);

    // Unrelated events cannot complete a leased transfer.
    router.on_kv_loaded(KvLoadedMsg {
        req_id: waiter.job.req_id,
        ticket: Some(ticket),
        handoff: None,
        ok: true,
        error: None,
    });
    assert!(router.take_actions().is_empty());
    // Notify dependants immediately while retaining the actual DMA references.
    router.cancel_job(owner.job.req_id);
    let actions = router.take_actions();
    assert!(
        actions.iter().any(|a| matches!(
            a,
            RouterAction::SharedLoadDone { node_id, msg }
                if *node_id == n2.node_id && msg.ticket == ticket && !msg.ok
        )),
        "expected SharedLoadDone(ok=false) on owner cancel: {actions:?}"
    );

    assert!(router.contains_request(owner.job.req_id));
    assert!(router.request_ingress(owner.job.req_id).is_none());
    assert!(router.request_ingress(waiter.job.req_id).is_some());
    router.cancel_job(owner.job.req_id);
    assert!(router.take_actions().is_empty());
    // A new request must not subscribe to a failed broadcast that already went out.
    assert!(
        router
            .submit_job(make_job(4, "fast", vec![1; 4], vec![9001]))
            .accepted
    );
    router.step();
    let retry = router
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } if cmd.job.req_id == ReqId(4) => Some(cmd),
            _ => None,
        })
        .expect("new load before the old DMA receipt");
    assert!(retry.shared_tickets.is_empty());
    assert_ne!(retry.load_ticket.expect("new owner"), ticket);
    assert_ne!(retry.loads[0].dst, owner.loads[0].dst);
    router.cancel_job(retry.job.req_id);
    router.on_finish_lease(FinishLeaseMsg {
        output_keys: Vec::new(),
        outputs: 0,
        req_id: retry.job.req_id,
        lease: retry.lease,
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    router.on_finish_lease(FinishLeaseMsg {
        output_keys: Vec::new(),
        outputs: 0,
        req_id: owner.job.req_id,
        lease: owner.lease,
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    router.on_finish_lease(FinishLeaseMsg {
        output_keys: Vec::new(),
        outputs: 0,
        req_id: waiter.job.req_id,
        lease: waiter.lease,
        error: Some("shared load failed".into()),
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    assert_eq!(
        router
            .cache()
            .pool_available_min(n2.replicas[0].workspace().unwrap().workspace_pool),
        Some(8)
    );
}

#[test]
fn finish_lease_error_emits_job_failed_and_drops_media() {
    let mut router = Router::new(post_prefill_policy(), RouterConfig::default());
    let caps = test_caps("test-model", 4);
    let reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "pd-err".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.65:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![
                    ReplicaRegistration::Managed(keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    }),
                    ReplicaRegistration::Managed(keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("fast")),
                        ep_name: "d0".into(),
                        capabilities: caps,
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    }),
                ],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();

    // Case 1: Prefilling ends with FinishLeaseMsg { error: Some(...) } -> DropMedia + JobFailed.
    let mut job1 = make_job(1, "fast", vec![1; 4], vec![101]);
    job1.media_blobs.push(MediaBlobRef {
        worker_proc: "pp-node".into(),
        worker_ep: "pp".into(),
        worker_link_addr: None,
        blob_id: 77,
        media_id: [3u8; 16],
        compressed_bytes: 64,
        target_width: 64,
        target_height: 64,
        grid_h: 1,
        grid_w: 1,
    });
    assert!(router.submit_job(job1).accepted);
    router.step();
    let p_cmd = match router.take_actions().pop().unwrap() {
        RouterAction::RunPrefill { cmd, .. } => cmd,
        other => panic!("expected RunPrefill, got {other:?}"),
    };
    // Duplicate req_id while active must be rejected.
    assert!(
        !router
            .submit_job(make_job(1, "fast", vec![1; 4], vec![101]))
            .accepted
    );

    router.on_finish_lease(FinishLeaseMsg {
        output_keys: Vec::new(),
        outputs: 0,
        req_id: ReqId(1),
        lease: p_cmd.lease,
        error: Some("cuda oom during prefill".into()),
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    let actions = router.take_actions();
    assert!(
        actions
            .iter()
            .any(|a| matches!(a, RouterAction::DropMedia { msg, .. } if msg.blob_ids == vec![77]))
    );
    assert!(actions.iter().any(|a| matches!(
        a,
        RouterAction::JobFailed { msg, .. }
            if msg.req_id == ReqId(1) && msg.error.message.contains("cuda oom during prefill")
    )));

    // Case 2: Decoding ends with FinishLeaseMsg { error: Some(...) } -> JobFailed.
    assert!(
        router
            .submit_job(make_job(2, "fast", vec![1; 6], vec![102]))
            .accepted
    );
    router.step();
    let p_cmd2 = match router.take_actions().pop().unwrap() {
        RouterAction::RunPrefill { cmd, .. } => cmd,
        other => panic!("expected RunPrefill, got {other:?}"),
    };
    router.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: ReqId(2),
            prefill_node: reg.node_id,
            prefill_replica: p_cmd2.replica_id,
            prefill_lease: p_cmd2.lease,
            first_token: 5,
            first_token_logprob: None,
            sealed_pages: 1,
            tail_pages: vec![(KindId(0), p_cmd2.page_tables[0].1[1])],
            state_slots: vec![p_cmd2.private_slots[0]],
            prompt_usage: PromptUsage::default(),
        },
        sealed: vec![(PageKey(102), Vec::new())],
        error: None,
    });
    // Duplicate req_id while in DecodeQueue must also be rejected.
    assert!(
        !router
            .submit_job(make_job(2, "fast", vec![1; 6], vec![102]))
            .accepted
    );

    router.step();
    let d_cmd = match router.take_actions().pop().unwrap() {
        RouterAction::StartDecode { cmd, .. } => cmd,
        other => panic!("expected StartDecode, got {other:?}"),
    };
    router.on_kv_loaded(KvLoadedMsg {
        req_id: ReqId(2),
        ticket: d_cmd.load_ticket,
        handoff: Some(keel_engine_protocol::TransferId(d_cmd.lease.0)),
        ok: true,
        error: None,
    });
    router.on_finish_lease(FinishLeaseMsg {
        output_keys: Vec::new(),
        outputs: 0,
        req_id: ReqId(2),
        lease: d_cmd.lease,
        error: Some("engine crashed mid-decode".into()),
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    let actions2 = router.take_actions();
    assert!(actions2.iter().any(|a| matches!(
        a,
        RouterAction::JobFailed { msg, .. }
            if msg.req_id == ReqId(2) && msg.error.message.contains("engine crashed mid-decode")
    )));

    // Case 3: KvLoaded { ok: false, error: Some(...) } forwards exact error message.
    assert!(
        router
            .submit_job(make_job(3, "fast", vec![1; 6], vec![103]))
            .accepted
    );
    router.step();
    let p_cmd3 = match router.take_actions().pop().unwrap() {
        RouterAction::RunPrefill { cmd, .. } => cmd,
        other => panic!("expected RunPrefill, got {other:?}"),
    };
    router.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: ReqId(3),
            prefill_node: reg.node_id,
            prefill_replica: p_cmd3.replica_id,
            prefill_lease: p_cmd3.lease,
            first_token: 6,
            first_token_logprob: None,
            sealed_pages: 1,
            tail_pages: vec![(KindId(0), p_cmd3.page_tables[0].1[1])],
            state_slots: vec![p_cmd3.private_slots[0]],
            prompt_usage: PromptUsage::default(),
        },
        sealed: vec![(PageKey(103), Vec::new())],
        error: None,
    });
    router.step();
    let d_cmd3 = match router.take_actions().pop().unwrap() {
        RouterAction::StartDecode { cmd, .. } => cmd,
        other => panic!("expected StartDecode, got {other:?}"),
    };
    router.on_kv_loaded(KvLoadedMsg {
        req_id: ReqId(3),
        ticket: d_cmd3.load_ticket,
        handoff: Some(keel_engine_protocol::TransferId(d_cmd3.lease.0)),
        ok: false,
        error: Some("rdma timeout on peer 198.51.100.65".into()),
    });
    let actions3 = router.take_actions();
    assert!(actions3.iter().any(|a| matches!(
        a,
        RouterAction::JobFailed { msg, .. }
            if msg.req_id == ReqId(3)
                && msg.error.message.contains("rdma timeout on peer 198.51.100.65")
    )));
}

#[test]
fn cluster_info_rpc_reports_healthy_counts_and_deduped_domains() {
    let link = Link::new(LinkConfig {
        name: "info-test".into(),
        ..Default::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let mut gw_ep = link.endpoint("gw", EndpointOpts::default()).unwrap();

    let mut router = Router::new(default_policy(), RouterConfig::default());
    let caps_a = test_caps("model-a", 4);
    let mut caps_b = test_caps("model-b", 4);
    caps_b.cache_compat = format!("{:032x}", 0xBEEFu128);

    let reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "n1".into(),
                control_ep: "ctrl".into(),
                link_addr: Some("tcp:127.0.0.1:9100".into()),
                transport_peer_addr: "loopback:n1".into(),
                host_mem_bytes: 0,
                preprocess: Some(PreprocessWorkerInfo {
                    ep_name: "pp".into(),
                    models: vec!["model-a".into(), "model-b".into()],
                    cpu_cores: 8,
                    stash_capacity_bytes: 1 << 20,
                }),
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![
                    ReplicaRegistration::Managed(keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps_a.clone(),
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    }),
                    ReplicaRegistration::Managed(keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("fast")),
                        ep_name: "d0".into(),
                        capabilities: caps_a.clone(),
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    }),
                    ReplicaRegistration::Managed(keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("fast")),
                        ep_name: "d1".into(),
                        capabilities: caps_b.clone(),
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    }),
                ],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    assert_eq!(reg.replicas.len(), 3);

    let mut router_svc = RouterEndpoint::new(router, link.clone(), router_ep);
    let call_id = gw_ep
        .call(
            router_addr,
            &CLUSTER_INFO,
            ClusterInfoReq {},
            CallOpts::default(),
        )
        .unwrap();

    let mut reply = None;
    for _ in 0..50 {
        link.poll();
        router_svc.poll();
        while let Some(ev) = gw_ep.poll() {
            if let Incoming::Reply { call, result } = ev
                && call == call_id
            {
                reply = Some(result.unwrap().take(&CLUSTER_INFO).unwrap());
            }
        }
        if reply.is_some() {
            break;
        }
    }
    let reply = reply.expect("CLUSTER_INFO reply");
    assert_eq!(reply.healthy_prefill_replicas, 1);
    assert_eq!(reply.healthy_decode_replicas, 2);
    assert_eq!(reply.healthy_preprocess_workers, 1);
    // model-a appears on both Prefill and Decode replicas, must be deduplicated.
    assert_eq!(reply.cache_domains.len(), 2);
    assert_eq!(
        reply.routes,
        vec![(
            "model-a".into(),
            TierId::new("fast"),
            CacheDomain::from_capabilities(&caps_a),
            true,
        )]
    );
    assert!(
        reply
            .cache_domains
            .contains(&("model-a".into(), CacheDomain::from_capabilities(&caps_a)))
    );
    assert!(
        reply
            .cache_domains
            .contains(&("model-b".into(), CacheDomain::from_capabilities(&caps_b)))
    );
}

#[test]
fn migration_targets_stay_reserved_until_lost_executor_is_fenced() {
    let mut policy = default_policy();
    policy.prefill.extra_pages = 0;
    let mut router = Router::new(
        policy,
        RouterConfig {
            min_gather_tokens: 0,
            ..RouterConfig::default()
        },
    );
    let caps = test_caps("test-model", 4);
    let domain = CacheDomain::from_capabilities(&caps);

    let cold_node = router
        .register_node(
            RegisterNodeReq {
                proc_name: "cold-survivor".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.82:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: vec![HostPoolRegistration {
                    tier: CacheTier::HostPool,
                    domain: domain.clone(),
                    slots_per_kind: vec![(KindId(0), 8)],
                    exports: Vec::new(),
                    handoff_staging_slots: 0,
                    staging_exports: Vec::new(),
                    scope: keel_router::StorageScope::Local,
                }],
                replicas: Vec::new(),
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let cold_pool = cold_node.host_pools[0].0;

    let src_node = router
        .register_node(
            RegisterNodeReq {
                proc_name: "src-dying".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.81:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps,
                        slots_per_kind: vec![4, 2],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let gpu_pool = src_node.replicas[0].workspace().unwrap().workspace_pool;

    // Seal 3 pages on src_node GPU and unpin.
    assert!(
        router
            .submit_job(make_job(1, "fast", vec![1; 12], vec![1, 2, 3]))
            .accepted
    );
    router.step();
    let p_cmd = match router.take_actions().pop().unwrap() {
        RouterAction::RunPrefill { cmd, .. } => cmd,
        other => panic!("expected RunPrefill, got {other:?}"),
    };
    router.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: ReqId(1),
            prefill_node: src_node.node_id,
            prefill_replica: p_cmd.replica_id,
            prefill_lease: p_cmd.lease,
            first_token: 1,
            first_token_logprob: None,
            sealed_pages: 3,
            tail_pages: Vec::new(),
            state_slots: Vec::new(),
            prompt_usage: PromptUsage::default(),
        },
        sealed: vec![
            (PageKey(1), Vec::new()),
            (PageKey(2), Vec::new()),
            (PageKey(3), Vec::new()),
        ],
        error: None,
    });
    router.cancel_job(ReqId(1));
    router.take_actions();

    // Start eviction from src_node GPU -> cold_node ClusterCold (reserves 3 slots on cold_node).
    router.drive_reclaim_chain(
        ReclaimPlan {
            pool: gpu_pool,
            kind: KindId(0),
            target_free: 4,
            max_nodes: 8,
        },
        0,
    );
    let moves: Vec<_> = router
        .take_actions()
        .into_iter()
        .filter(|a| matches!(a, RouterAction::ReclaimMove { .. }))
        .collect();
    assert!(!moves.is_empty());
    assert_eq!(router.cache().pool_available_min(cold_pool), Some(5));

    router.on_node_down(src_node.node_id);
    assert_eq!(router.cache().pool_available_min(cold_pool), Some(5));
    assert_eq!(router.unfenced_operations(src_node.node_id), moves.len());
    use keel_router::router::{FenceStatus, FenceTarget, TransportFenceProvider};
    struct Provider(FenceStatus);
    impl TransportFenceProvider for Provider {
        fn poll_fence(&mut self, _: FenceTarget) -> FenceStatus {
            self.0
        }
    }
    let id = src_node.node_id;
    let target = router.fence_target(id).unwrap();
    assert_eq!(router.retired_nodes()[0].pending_transfers, moves.len());
    // Confirmation may arrive after the retired instance left membership.
    use keel_router::router::{DrainSpec, DrainTarget, NodeCommand};
    router
        .submit_command(
            id,
            NodeCommand::Drain(DrainSpec {
                target: DrainTarget::Deregistered,
                ..DrainSpec::default()
            }),
        )
        .unwrap();
    assert!(router.cluster().node(id).is_none());
    assert_eq!(router.fence_target(id), Some(target));
    for stale in [
        FenceTarget {
            epoch: target.epoch ^ 1,
            ..target
        },
        FenceTarget {
            generation: target.generation + 1,
            ..target
        },
        FenceTarget {
            incarnation: keel_router::IncarnationId(99),
            ..target
        },
        FenceTarget {
            node_id: cold_node.node_id,
            ..target
        },
    ] {
        assert_eq!(
            router.poll_transport_fence(id, &mut Provider(FenceStatus::Confirmed(stale))),
            FenceStatus::Failed,
        );
        assert_eq!(router.cache().pool_available_min(cold_pool), Some(5));
    }
    let status = FenceStatus::Confirmed(target);
    assert_eq!(
        router.poll_transport_fence(id, &mut Provider(status)),
        status
    );
    assert!(!router.confirm_io_stopped(target));
    assert_eq!(router.retired_nodes()[0].pending_io, 0);
    assert_eq!(router.cache().pool_available_min(cold_pool), Some(8));
    assert_eq!(router.unfenced_operations(src_node.node_id), 0);
}

#[test]
fn decode_exhausted_triggers_targeted_reclaim_and_failed_reclaim_does_not_loop() {
    let mut policy = post_prefill_policy();
    policy.prefill.extra_pages = 0;
    policy.decode.default_decode_pages = 0;
    // Set low_free_percent = 0 so watermark maintenance alone would never trigger reclaim.
    policy.cache.low_free_percent = 0;
    let mut router = Router::new(policy, RouterConfig::default());
    let caps = test_caps("test-model", 4);
    let domain = CacheDomain::from_capabilities(&caps);

    let p_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p-node".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.97:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();

    // Decode node with LocalWarm (4 slots) -> ClusterCold (4 slots) and tight 4-slot GPU workspace.
    let cold_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "cold-node".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.99:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: vec![HostPoolRegistration {
                    tier: CacheTier::HostPool,
                    domain: domain.clone(),
                    slots_per_kind: vec![(KindId(0), 4)],
                    exports: Vec::new(),
                    handoff_staging_slots: 0,
                    staging_exports: Vec::new(),
                    scope: keel_router::StorageScope::Local,
                }],
                replicas: Vec::new(),
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let _ = cold_reg;

    let d_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "d-node".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.98:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: vec![HostPoolRegistration {
                    tier: CacheTier::HostLocal,
                    domain: domain.clone(),
                    slots_per_kind: vec![(KindId(0), 4)],
                    exports: Vec::new(),
                    handoff_staging_slots: 0,
                    staging_exports: Vec::new(),
                    scope: keel_router::StorageScope::Local,
                }],
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("fast")),
                        ep_name: "d0".into(),
                        capabilities: caps,
                        slots_per_kind: vec![4, 2],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let d_warm = d_reg.host_pools[0].0;
    let d_gpu = d_reg.replicas[0].workspace().unwrap().workspace_pool;

    // Seed 3 cached pages on Decode GPU via a completed req 1 (leaves only 1 free slot on D GPU).
    assert!(
        router
            .submit_job(make_job(1, "fast", vec![1; 12], vec![10, 11, 12]))
            .accepted
    );
    router.step();
    let p1 = match router.take_actions().pop().unwrap() {
        RouterAction::RunPrefill { cmd, .. } => cmd,
        other => panic!("expected RunPrefill, got {other:?}"),
    };
    router.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: ReqId(1),
            prefill_node: p_reg.node_id,
            prefill_replica: p1.replica_id,
            prefill_lease: p1.lease,
            first_token: 1,
            first_token_logprob: None,
            sealed_pages: 3,
            tail_pages: Vec::new(),
            state_slots: Vec::new(),
            prompt_usage: PromptUsage::default(),
        },
        sealed: vec![
            (PageKey(10), Vec::new()),
            (PageKey(11), Vec::new()),
            (PageKey(12), Vec::new()),
        ],
        error: None,
    });
    router.step();
    let d1 = match router.take_actions().pop().unwrap() {
        RouterAction::StartDecode { cmd, .. } => cmd,
        other => panic!("expected StartDecode, got {other:?}"),
    };
    router.on_kv_loaded(KvLoadedMsg {
        req_id: ReqId(1),
        ticket: d1.load_ticket,
        handoff: Some(keel_engine_protocol::TransferId(d1.lease.0)),
        ok: true,
        error: None,
    });
    router.on_finish_lease(FinishLeaseMsg {
        output_keys: Vec::new(),
        outputs: 0,
        req_id: ReqId(1),
        lease: d1.lease,
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    assert_eq!(router.cache().pool_available_min(d_gpu), Some(1));

    // Req 2 needs 3 pages on Decode GPU (only 1 free) -> drive_decode hits Exhausted and must
    // trigger targeted drive_reclaim_chain on d_gpu even though low_free_percent == 0!
    assert!(
        router
            .submit_job(make_job(2, "fast", vec![2; 12], vec![20, 21, 22]))
            .accepted
    );
    router.step();
    let p2 = match router.take_actions().pop().unwrap() {
        RouterAction::RunPrefill { cmd, .. } => cmd,
        other => panic!("expected RunPrefill, got {other:?}"),
    };
    router.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: ReqId(2),
            prefill_node: p_reg.node_id,
            prefill_replica: p2.replica_id,
            prefill_lease: p2.lease,
            first_token: 2,
            first_token_logprob: None,
            sealed_pages: 3,
            tail_pages: Vec::new(),
            state_slots: Vec::new(),
            prompt_usage: PromptUsage::default(),
        },
        sealed: vec![
            (PageKey(20), Vec::new()),
            (PageKey(21), Vec::new()),
            (PageKey(22), Vec::new()),
        ],
        error: None,
    });
    router.step();
    let reclaim_cmds: Vec<_> = router
        .take_actions()
        .into_iter()
        .filter_map(|a| match a {
            RouterAction::ReclaimMove { cmd, .. } => Some(cmd),
            _ => None,
        })
        .collect();
    assert!(
        !reclaim_cmds.is_empty(),
        "expected drive_decode Exhausted to trigger targeted ReclaimMove"
    );

    // Fill d_warm via completion, then force a cascading reclaim and fail it -> must NOT loop.
    for cmd in reclaim_cmds {
        router.on_reclaim_done(ReclaimDoneMsg {
            ticket: cmd.ticket,
            ok: true,
        });
    }
    router.take_actions();
    let plan = ReclaimPlan {
        pool: d_warm,
        kind: KindId(0),
        target_free: 4,
        max_nodes: 8,
    };
    router.drive_reclaim_chain(plan, 0);
    let warm_moves: Vec<_> = router
        .take_actions()
        .into_iter()
        .filter_map(|a| match a {
            RouterAction::ReclaimMove { cmd, .. } => Some(cmd),
            _ => None,
        })
        .collect();
    assert!(!warm_moves.is_empty());
    for cmd in warm_moves {
        router.on_reclaim_done(ReclaimDoneMsg {
            ticket: cmd.ticket,
            ok: false,
        });
    }
    // Demand retries and maintenance both enter the source pool's cooldown.
    assert!(router.drive_reclaim_chain(plan, 0).batches.is_empty());
    assert!(
        router.take_actions().is_empty(),
        "failed ReclaimDone must not synchronously re-emit ReclaimMove"
    );
}

#[test]
fn multi_domain_staging_pools_are_isolated_on_same_node() {
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let mut caps_a = test_caps("model-a", 4);
    caps_a.cache_compat = format!("{:032x}", 0x1111u128);
    let dom_a = CacheDomain::from_capabilities(&caps_a);

    let mut caps_b = test_caps("model-b", 4);
    caps_b.cache_compat = format!("{:032x}", 0x2222u128);
    let dom_b = CacheDomain::from_capabilities(&caps_b);

    let reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "multi-dom-staging".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.113:9000".into(),
                host_mem_bytes: 128 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: vec![
                    HostPoolRegistration {
                        tier: CacheTier::HostLocal,
                        domain: dom_a.clone(),
                        slots_per_kind: vec![(KindId(0), 8)],
                        exports: Vec::new(),
                        handoff_staging_slots: 2,
                        staging_exports: Vec::new(),
                        scope: keel_router::StorageScope::Local,
                    },
                    HostPoolRegistration {
                        tier: CacheTier::HostLocal,
                        domain: dom_b.clone(),
                        slots_per_kind: vec![(KindId(0), 8)],
                        exports: Vec::new(),
                        handoff_staging_slots: 3,
                        staging_exports: Vec::new(),
                        scope: keel_router::StorageScope::Local,
                    },
                ],
                replicas: Vec::new(),
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();

    assert_eq!(
        router
            .cluster()
            .staging_free_slots_for_domain(reg.node_id, &dom_a),
        2
    );
    assert_eq!(
        router
            .cluster()
            .staging_free_slots_for_domain(reg.node_id, &dom_b),
        3
    );
    let grant_a = router
        .cluster_mut()
        .alloc_handoff_staging(reg.node_id, &dom_a)
        .expect("grant_a");
    assert_eq!(
        router
            .cluster()
            .staging_free_slots_for_domain(reg.node_id, &dom_a),
        1
    );
    assert_eq!(
        router
            .cluster()
            .staging_free_slots_for_domain(reg.node_id, &dom_b),
        3
    );
    router.cluster_mut().free_handoff_staging(&grant_a);
    assert_eq!(
        router
            .cluster()
            .staging_free_slots_for_domain(reg.node_id, &dom_a),
        2
    );
}

#[test]
fn router_endpoint_failed_send_rolls_back_active_state_and_emits_job_failed() {
    let link = Link::new(LinkConfig {
        name: "rollback-test".into(),
        ..Default::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let mut gw_ep = link.endpoint("gw", EndpointOpts::default()).unwrap();
    let mut node_p_ep = link.endpoint("node-p", EndpointOpts::default()).unwrap();
    let gw_ep_id = gw_ep.addr().ep.0;

    let mut router_svc = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default())
            .with_usage_policy(TestUsage::default()),
        link.clone(),
        router_ep,
    );
    let caps = test_caps("test-model", 2);
    let reg_call = node_p_ep
        .call(
            router_addr,
            &REGISTER_NODE,
            RegisterNodeReq {
                proc_name: "rollback-test".into(),
                control_ep: "node-p".into(),
                link_addr: None,
                transport_peer_addr: "loopback:p".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps,
                        slots_per_kind: vec![8, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            CallOpts::default(),
        )
        .unwrap();
    link.poll();
    router_svc.poll();
    link.poll();
    let reg_reply = match node_p_ep.poll().expect("reg reply") {
        Incoming::Reply { call, result } => {
            assert_eq!(call, reg_call);
            result.unwrap().take(&REGISTER_NODE).unwrap()
        }
        other => panic!("unexpected {other:?}"),
    };
    let p_rep = reg_reply.replicas[0].replica_id;
    let p_pool = reg_reply.replicas[0].workspace().unwrap().workspace_pool;

    // Close node_p_ep so sending RunPrefill fails with NoEndpoint -> must roll back lease,
    // decrement active_seqs, and deliver JOB_FAILED to gw_ep!
    drop(node_p_ep);
    let mut job = make_job(42, "fast", vec![1; 4], vec![4201]);
    job.billing = keel_router::BillingIdentity::Explicit(BillSalt(7));
    job.ingress = IngressReturn {
        proc_name: "rollback-test".into(),
        ep_id: gw_ep_id,
        link_addr: None,
    };
    assert!(router_svc.router_mut().submit_job(job).accepted);
    router_svc.poll();
    link.poll();

    assert_eq!(router_svc.router().active_count(), 0);
    assert_eq!(
        router_svc
            .router()
            .cluster()
            .replica(p_rep)
            .unwrap()
            .load
            .active_seqs,
        0
    );
    assert_eq!(
        router_svc.router().cache().pool_available_min(p_pool),
        Some(8)
    );
    let failed = match gw_ep.poll().expect("JOB_FAILED delivered to gateway") {
        Incoming::Message(env) => env.take(&keel_router::wire::JOB_FAILED).unwrap(),
        other => panic!("unexpected {other:?}"),
    };
    assert_eq!(failed.req_id, ReqId(42));
    let groups = router_svc.router().admin_cluster_status().cache_usage;
    let stats = &groups[0];
    assert_eq!((stats.failed, stats.inflight, stats.commits), (1, 0, 0));
    assert_eq!((stats.dispatch_failures, stats.prompt_tokens), (1, 0));
    let removed = router_svc.router_mut().on_trim_salt(&TrimSaltReq {
        salt: BillSalt(7),
        max_records: 0,
        max_pages: 0,
        ttl_ms: None,
    });
    assert_eq!(
        removed.pages, 0,
        "undeliverable prompts never publish reusable history"
    );
}

#[test]
fn offload_handoff_pin_prevents_eviction_until_decode_admit() {
    let mut policy = default_policy();
    policy.prefill.extra_pages = 0;
    policy.decode.offload_wait_threshold = Duration::ZERO;
    let mut router = Router::new(policy, RouterConfig::default());
    let caps = test_caps("test-model", 4);
    let domain = CacheDomain::from_capabilities(&caps);

    let p_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p-pin-offload".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.145:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: vec![HostPoolRegistration {
                    tier: CacheTier::HostLocal,
                    domain: domain.clone(),
                    slots_per_kind: vec![(KindId(0), 2)],
                    exports: Vec::new(),
                    handoff_staging_slots: 2,
                    staging_exports: Vec::new(),
                    scope: keel_router::StorageScope::Local,
                }],
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![4, 2],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let gpu_pool = p_reg.replicas[0].workspace().unwrap().workspace_pool;
    let host_pool = p_reg.host_pools[0].0;

    // Run Prefill for req 1 (1 sealed page + tail), finish Prefill, offload to HostHandoffStaging.
    assert!(
        router
            .submit_job(make_job(1, "fast", vec![1; 6], vec![701]))
            .accepted
    );
    router.step();
    let p_cmd = match router.take_actions().pop().unwrap() {
        RouterAction::RunPrefill { cmd, .. } => cmd,
        other => panic!("expected RunPrefill, got {other:?}"),
    };
    router.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: ReqId(1),
            prefill_node: p_reg.node_id,
            prefill_replica: p_cmd.replica_id,
            prefill_lease: p_cmd.lease,
            first_token: 42,
            first_token_logprob: None,
            sealed_pages: 1,
            tail_pages: vec![(KindId(0), p_cmd.page_tables[0].1[1])],
            state_slots: vec![p_cmd.private_slots[0]],
            prompt_usage: PromptUsage::default(),
        },
        sealed: vec![(PageKey(701), Vec::new())],
        error: None,
    });
    router.step();
    let off = router
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::OffloadHandoff { cmd, .. } => Some(cmd),
            _ => None,
        })
        .expect("OffloadHandoff");
    router.on_handoff_offloaded(HandoffOffloadedMsg {
        req_id: ReqId(1),
        ticket: off.ticket,
        ok: true,
    });

    // Aggressive reclaim on both GPU and HostLocal must NOT evict pinned page 701.
    for pool in [gpu_pool, host_pool] {
        router.drive_reclaim_chain(
            ReclaimPlan {
                pool,
                kind: KindId(0),
                target_free: 4,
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
    }
    assert_eq!(
        router
            .cache()
            .query_prefix(&domain, &[PageKey(701)], &[], None)
            .usable_pages,
        1
    );

    // Late-arriving Decode replica must dispatch cleanly with zero kv_evicted_before_decode!
    let d_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "d-pin-offload".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.146:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("fast")),
                        ep_name: "d0".into(),
                        capabilities: caps,
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    router.step();
    let actions = router.take_actions();
    assert_eq!(
        actions.len(),
        1,
        "expected only StartDecode, got {actions:?}"
    );
    let d_cmd = match actions.into_iter().next().unwrap() {
        RouterAction::StartDecode { cmd, .. } => cmd,
        other => panic!("unexpected action {other:?}"),
    };
    assert_eq!(d_cmd.handoff.sealed_pages, 1);
    assert_eq!(d_cmd.loads.len(), 1);

    // Complete Decode and verify the PinId was released so reclaim can now evict page 701.
    router.on_kv_loaded(KvLoadedMsg {
        req_id: ReqId(1),
        ticket: d_cmd.load_ticket,
        handoff: Some(keel_engine_protocol::TransferId(d_cmd.lease.0)),
        ok: true,
        error: None,
    });
    router.on_finish_lease(FinishLeaseMsg {
        output_keys: Vec::new(),
        outputs: 0,
        req_id: ReqId(1),
        lease: d_cmd.lease,
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    for pool in [
        gpu_pool,
        host_pool,
        d_reg.replicas[0].workspace().unwrap().workspace_pool,
    ] {
        router.drive_reclaim_chain(
            ReclaimPlan {
                pool,
                kind: KindId(0),
                target_free: 16,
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
    }
    assert_eq!(
        router
            .cache()
            .query_prefix(&domain, &[PageKey(701)], &[], None)
            .usable_pages,
        0
    );
}

#[test]
fn prefill_queue_soft_pin_respects_budget_and_ttl() {
    let mut policy = default_policy();
    policy.prefill.extra_pages = 0;
    let mut router = Router::new(
        policy,
        RouterConfig {
            max_pinned_queue_pages: 4,
            queue_pin_ttl: Duration::from_millis(30),
            min_gather_tokens: 0,
            ..RouterConfig::default()
        },
    );
    let mut caps = test_caps("test-model", 4);
    caps.max_seqs = 1;
    let domain = CacheDomain::from_capabilities(&caps);

    // Leaf GPU workspace (no persistent pools below) so unpinned pages evaporate on reclaim.
    let p_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p-qpin".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.193:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps,
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let gpu_pool = p_reg.replicas[0].workspace().unwrap().workspace_pool;
    let p_rep = p_reg.replicas[0].replica_id;

    // Seed 3 cached pages [801, 802, 803], finish Prefill, and release lease via cancel.
    assert!(
        router
            .submit_job(make_job(1, "fast", vec![1; 12], vec![801, 802, 803]))
            .accepted
    );
    router.step();
    let seed = match router.take_actions().pop().unwrap() {
        RouterAction::RunPrefill { cmd, .. } => cmd,
        other => panic!("expected RunPrefill, got {other:?}"),
    };
    router.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: ReqId(1),
            prefill_node: p_reg.node_id,
            prefill_replica: p_rep,
            prefill_lease: seed.lease,
            first_token: 1,
            first_token_logprob: None,
            sealed_pages: 3,
            tail_pages: Vec::new(),
            state_slots: Vec::new(),
            prompt_usage: PromptUsage::default(),
        },
        sealed: vec![
            (PageKey(801), Vec::new()),
            (PageKey(802), Vec::new()),
            (PageKey(803), Vec::new()),
        ],
        error: None,
    });
    router.cancel_job(ReqId(1));
    router.take_actions();

    let workspace = router.cluster().replica(p_rep).unwrap();
    assert_eq!(
        router
            .cache()
            .workspace_prefixes(&[PageKey(801), PageKey(802), PageKey(803)], &[workspace],),
        vec![(p_rep, 3)]
    );
    assert_eq!(
        router
            .cache()
            .workspace_prefixes(&[PageKey(801), PageKey(999), PageKey(803)], &[workspace],),
        vec![(p_rep, 1)]
    );

    // Mark replica draining so subsequent jobs stay in prefill_queue without dispatching.
    router.apply_heartbeat(&NodeHeartbeatMsg {
        generation: 0,
        group_usage: Vec::new(),
        node_id: p_reg.node_id,
        preprocess: None,
        replicas: vec![ReplicaLoadReport {
            replica_id: p_rep,
            active_seqs: 0,
            queued_tokens: 0,
            active_kv_tokens: 0,
            free_kv_slots: 13,
            tpot_us: 0,
            healthy: true,
            draining: true,
            sched: Default::default(),
            ..Default::default()
        }],
        incarnation: keel_router::IncarnationId::default(),
        transfer_lanes: Default::default(),
    });

    // Req 2 hits 3 cached pages (<= budget 4) -> soft-pinned!
    assert!(
        router
            .submit_job(make_job(2, "fast", vec![1; 12], vec![801, 802, 803]))
            .accepted
    );
    assert_eq!(router.prefill_queue_pinned_pages(), 3);

    // Req 3 also hits 3 pages, but 3 + 3 > 4 -> budget caps it (not pinned).
    assert!(
        router
            .submit_job(make_job(3, "fast", vec![1; 12], vec![801, 802, 803]))
            .accepted
    );
    assert_eq!(router.prefill_queue_pinned_pages(), 3);

    // While req 2 holds its soft pin, reclaim cannot evict [801, 802, 803].
    router.drive_reclaim_chain(
        ReclaimPlan {
            pool: gpu_pool,
            kind: KindId(0),
            target_free: 16,
            max_nodes: 8,
        },
        0,
    );
    assert_eq!(
        router
            .cache()
            .query_prefix(
                &domain,
                &[PageKey(801), PageKey(802), PageKey(803)],
                &[],
                None
            )
            .usable_pages,
        3
    );

    // After queue_pin_ttl expires, step() releases req 2's soft pin and reclaim evicts the pages.
    std::thread::sleep(Duration::from_millis(40));
    router.step();
    assert_eq!(router.prefill_queue_pinned_pages(), 0);
    router.drive_reclaim_chain(
        ReclaimPlan {
            pool: gpu_pool,
            kind: KindId(0),
            target_free: 16,
            max_nodes: 8,
        },
        0,
    );
    assert_eq!(
        router
            .cache()
            .query_prefix(
                &domain,
                &[PageKey(801), PageKey(802), PageKey(803)],
                &[],
                None
            )
            .usable_pages,
        0
    );
}

#[test]
fn four_tier_cascading_eviction_and_top_down_source_selection() {
    use keel_router::CachePolicy;
    use keel_router::SlotLocation;

    // 1. Verify LocalityCachePolicy::select_load_source orders local GPU -> local HostLocal ->
    //    remote GPU -> local HostPool -> remote Host -> local Storage -> remote Storage.
    let cache_policy = default_policy().cache;
    let cands = [
        SlotLocation {
            slot: SlotRef {
                span: None,
                region: RegionId(1),
                index: 0,
            },
            node: NodeId(2),
            tier: CacheTier::Storage { priority: 1 },
            same_node_as_dst: false,
        },
        SlotLocation {
            slot: SlotRef {
                span: None,
                region: RegionId(2),
                index: 0,
            },
            node: NodeId(1),
            tier: CacheTier::Storage { priority: 0 },
            same_node_as_dst: true,
        },
        SlotLocation {
            slot: SlotRef {
                span: None,
                region: RegionId(3),
                index: 0,
            },
            node: NodeId(2),
            tier: CacheTier::HostPool,
            same_node_as_dst: false,
        },
        SlotLocation {
            slot: SlotRef {
                span: None,
                region: RegionId(5),
                index: 0,
            },
            node: NodeId(2),
            tier: CacheTier::GpuWorkspace,
            same_node_as_dst: false,
        },
        SlotLocation {
            slot: SlotRef {
                span: None,
                region: RegionId(4),
                index: 0,
            },
            node: NodeId(1),
            tier: CacheTier::HostLocal,
            same_node_as_dst: true,
        },
        SlotLocation {
            slot: SlotRef {
                span: None,
                region: RegionId(6),
                index: 0,
            },
            node: NodeId(1),
            tier: CacheTier::GpuWorkspace,
            same_node_as_dst: true,
        },
    ];
    assert_eq!(
        cache_policy
            .select_load_source(NodeId(1), &cands[..6])
            .unwrap()
            .region,
        RegionId(6)
    );
    assert_eq!(
        cache_policy
            .select_load_source(NodeId(1), &cands[..5])
            .unwrap()
            .region,
        RegionId(4)
    );
    assert_eq!(
        cache_policy
            .select_load_source(NodeId(1), &cands[..4])
            .unwrap()
            .region,
        RegionId(5)
    );
    assert_eq!(
        cache_policy
            .select_load_source(NodeId(1), &cands[..3])
            .unwrap()
            .region,
        RegionId(3)
    );
    assert_eq!(
        cache_policy
            .select_load_source(NodeId(1), &cands[..2])
            .unwrap()
            .region,
        RegionId(2)
    );
    assert_eq!(
        cache_policy
            .select_load_source(NodeId(1), &cands[..1])
            .unwrap()
            .region,
        RegionId(1)
    );

    // 2. Register 5-level chain in out-of-order sequence:
    //    GpuWorkspace -> HostLocal -> HostPool -> Storage(0) -> Storage(1)
    let mut policy = default_policy();
    policy.prefill.extra_pages = 0;
    let mut router = Router::new(
        policy,
        RouterConfig {
            min_gather_tokens: 0,
            ..RouterConfig::default()
        },
    );
    let caps = test_caps("test-model", 4);
    let domain = CacheDomain::from_capabilities(&caps);

    let s1_node = router
        .register_node(
            RegisterNodeReq {
                proc_name: "storage-1".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.218:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: vec![HostPoolRegistration {
                    tier: CacheTier::Storage { priority: 1 },
                    domain: domain.clone(),
                    slots_per_kind: vec![(KindId(0), 2)],
                    exports: Vec::new(),
                    handoff_staging_slots: 0,
                    staging_exports: Vec::new(),
                    scope: keel_router::StorageScope::Local,
                }],
                replicas: Vec::new(),
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let storage1 = s1_node.host_pools[0].0;

    let p_node = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p-5tier".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.209:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: vec![HostPoolRegistration {
                    tier: CacheTier::HostLocal,
                    domain: domain.clone(),
                    slots_per_kind: vec![(KindId(0), 2)],
                    exports: Vec::new(),
                    handoff_staging_slots: 0,
                    staging_exports: Vec::new(),
                    scope: keel_router::StorageScope::Local,
                }],
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps,
                        slots_per_kind: vec![2, 2],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let gpu = p_node.replicas[0].workspace().unwrap().workspace_pool;
    let host_local = p_node.host_pools[0].0;

    let s0_node = router
        .register_node(
            RegisterNodeReq {
                proc_name: "storage-0".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.217:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: vec![HostPoolRegistration {
                    tier: CacheTier::Storage { priority: 0 },
                    domain: domain.clone(),
                    slots_per_kind: vec![(KindId(0), 2)],
                    exports: Vec::new(),
                    handoff_staging_slots: 0,
                    staging_exports: Vec::new(),
                    scope: keel_router::StorageScope::Local,
                }],
                replicas: Vec::new(),
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let storage0 = s0_node.host_pools[0].0;

    let hp_node = router
        .register_node(
            RegisterNodeReq {
                proc_name: "host-pool".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.216:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: vec![HostPoolRegistration {
                    tier: CacheTier::HostPool,
                    domain: domain.clone(),
                    slots_per_kind: vec![(KindId(0), 2)],
                    exports: Vec::new(),
                    handoff_staging_slots: 0,
                    staging_exports: Vec::new(),
                    scope: keel_router::StorageScope::Local,
                }],
                replicas: Vec::new(),
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let host_pool = hp_node.host_pools[0].0;

    // Verify full 5-tier automatic chain wiring.
    assert_eq!(router.cache().pool_next(gpu), Some(host_local));
    assert_eq!(router.cache().pool_next(host_local), Some(host_pool));
    assert_eq!(router.cache().pool_next(host_pool), Some(storage0));
    assert_eq!(router.cache().pool_next(storage0), Some(storage1));
    assert_eq!(router.cache().pool_next(storage1), None);

    // Helper: seed 2 pages into GPU and release lease.
    let seed_two = |router: &mut Router<_>, req_id: u64, k1: u128, k2: u128| {
        assert!(
            router
                .submit_job(make_job(req_id, "fast", vec![1; 8], vec![k1, k2]))
                .accepted
        );
        router.step();
        let cmd = router
            .take_actions()
            .into_iter()
            .find_map(|a| match a {
                RouterAction::RunPrefill { cmd, .. } => Some(cmd),
                _ => None,
            })
            .expect("RunPrefill");
        router.on_prefill_done(PrefillDoneMsg {
            handoff: HandoffDesc {
                req_id: ReqId(req_id),
                prefill_node: p_node.node_id,
                prefill_replica: cmd.replica_id,
                prefill_lease: cmd.lease,
                first_token: 1,
                first_token_logprob: None,
                sealed_pages: 2,
                tail_pages: Vec::new(),
                state_slots: Vec::new(),
                prompt_usage: PromptUsage::default(),
            },
            sealed: vec![(PageKey(k1), Vec::new()), (PageKey(k2), Vec::new())],
            error: None,
        });
        router.cancel_job(ReqId(req_id));
        router.take_actions();
    };
    let flush_reclaim = |router: &mut Router<_>, pool: PoolId| {
        router.drive_reclaim_chain(
            ReclaimPlan {
                pool,
                kind: KindId(0),
                target_free: 2,
                max_nodes: 8,
            },
            0,
        );
        loop {
            let moves: Vec<keel_router::TicketId> = router
                .take_actions()
                .into_iter()
                .filter_map(|a| match a {
                    RouterAction::ReclaimMove { cmd, .. } => Some(cmd.ticket),
                    _ => None,
                })
                .collect();
            if moves.is_empty() {
                break;
            }
            for ticket in moves {
                router.on_reclaim_done(ReclaimDoneMsg { ticket, ok: true });
            }
        }
    };

    // Push 5 distinct 2-page batches through GPU -> HostLocal -> HostPool -> Storage(0) -> Storage(1).
    seed_two(&mut router, 1, 1001, 1002);
    flush_reclaim(&mut router, gpu); // batch 1 -> HostLocal
    seed_two(&mut router, 2, 2001, 2002);
    flush_reclaim(&mut router, gpu); // batch 1 -> HostPool, batch 2 -> HostLocal
    seed_two(&mut router, 3, 3001, 3002);
    flush_reclaim(&mut router, gpu); // batch 1 -> Storage(0), batch 2 -> HostPool, batch 3 -> HostLocal
    seed_two(&mut router, 4, 4001, 4002);
    flush_reclaim(&mut router, gpu); // batch 1 -> Storage(1), batch 2 -> Storage(0), batch 3 -> HostPool, batch 4 -> HostLocal
    seed_two(&mut router, 5, 5001, 5002); // batch 5 in GPU

    // Every single batch across all 5 tiers must remain resident and queryable!
    for &(k1, k2) in &[
        (1001, 1002),
        (2001, 2002),
        (3001, 3002),
        (4001, 4002),
        (5001, 5002),
    ] {
        assert_eq!(
            router
                .cache()
                .query_prefix(&domain, &[PageKey(k1), PageKey(k2)], &[], None)
                .usable_pages,
            2,
            "batch ({k1}, {k2}) missing across 5-tier hierarchy"
        );
    }
    assert_eq!(router.cache().pool_available_min(storage1), Some(0));
    assert_eq!(router.cache().pool_available_min(storage0), Some(0));
    assert_eq!(router.cache().pool_available_min(host_pool), Some(0));
    assert_eq!(router.cache().pool_available_min(host_local), Some(0));
    assert_eq!(router.cache().pool_available_min(gpu), Some(0));

    flush_reclaim(&mut router, storage1);
    let pools = router.admin_cluster_status().cache_pools;
    let stats = |pool| pools.iter().find(|p| p.pool == pool).unwrap();
    assert_eq!(stats(gpu).next, Some(host_local));
    assert!(stats(gpu).reclaim.tickets_committed > 0);
    assert_eq!(stats(gpu).reclaim.tickets_aborted, 0);
    assert_eq!(stats(storage1).reclaim.pages_removed, 2);
    assert_eq!(stats(storage1).occupancy[0].used, 0);
    assert_eq!(stats(storage1).next, None);

    // Failing Storage(0) node must automatically re-chain HostPool -> Storage(1)!
    router.on_node_down(s0_node.node_id);
    assert_eq!(router.cache().pool_next(host_pool), Some(storage1));
}

#[test]
fn short_remote_parents_and_local_pages_form_one_writable_chain() {
    let mut policy = default_policy();
    policy.prefill.extra_pages = 0;
    // A short remote parent is still needed for canonical publication.
    let mut router = Router::new(
        policy,
        RouterConfig {
            min_gather_tokens: 512,
            ..RouterConfig::default()
        },
    );
    let mut caps = test_caps("test-model", 4);
    caps.page_tokens = 64;
    let domain = CacheDomain::from_capabilities(&caps);

    let p_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p-gather".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.225:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: vec![HostPoolRegistration {
                    tier: CacheTier::HostLocal,
                    domain: domain.clone(),
                    slots_per_kind: vec![(KindId(0), 32)],
                    exports: Vec::new(),
                    handoff_staging_slots: 0,
                    staging_exports: Vec::new(),
                    scope: keel_router::StorageScope::Local,
                }],
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps,
                        slots_per_kind: vec![32, 8],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let gpu = p_reg.replicas[0].workspace().unwrap().workspace_pool;
    let p_rep = p_reg.replicas[0].replica_id;

    let run_and_seal =
        |router: &mut Router<_>, req_id: u64, keys: &[u128]| -> keel_router::wire::RunPrefillCmd {
            let tokens = vec![1u32; keys.len() * 64];
            assert!(
                router
                    .submit_job(make_job(req_id, "fast", tokens, keys.to_vec()))
                    .accepted
            );
            router.step();
            let cmd = router
                .take_actions()
                .into_iter()
                .find_map(|a| match a {
                    RouterAction::RunPrefill { cmd, .. } => Some(cmd),
                    _ => None,
                })
                .expect("RunPrefill");
            if let Some(t) = cmd.load_ticket {
                router.on_kv_loaded(KvLoadedMsg {
                    req_id: ReqId(req_id),
                    ticket: Some(t),
                    handoff: None,
                    ok: true,
                    error: None,
                });
            }
            let sealed: Vec<_> = keys[cmd.matched_pages as usize..]
                .iter()
                .map(|&k| (PageKey(k), Vec::new()))
                .collect();
            router.on_prefill_done(PrefillDoneMsg {
                handoff: HandoffDesc {
                    req_id: ReqId(req_id),
                    prefill_node: p_reg.node_id,
                    prefill_replica: p_rep,
                    prefill_lease: cmd.lease,
                    first_token: 1,
                    first_token_logprob: None,
                    sealed_pages: keys.len() as u32,
                    tail_pages: Vec::new(),
                    state_slots: Vec::new(),
                    prompt_usage: PromptUsage::default(),
                },
                sealed,
                error: None,
            });
            router.cancel_job(ReqId(req_id));
            router.take_actions();
            cmd
        };

    // Case 1: Seed 3 pages (192 tokens < 512) in L1 GPU -> same-node L1 reuse must STILL hit!
    let small_keys = [6001, 6002, 6003];
    let c1 = run_and_seal(&mut router, 1, &small_keys);
    assert_eq!(c1.matched_pages, 0);

    let c2 = run_and_seal(&mut router, 2, &small_keys);
    assert_eq!(
        c2.matched_pages, 3,
        "L1 GPU local prefix must be reused zero-copy below threshold"
    );
    assert!(c2.loads.is_empty());

    // A host parent needs three transfers despite the short match.
    router.drive_reclaim_chain(
        ReclaimPlan {
            pool: gpu,
            kind: KindId(0),
            target_free: 32,
            max_nodes: 16,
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
    let c3 = run_and_seal(&mut router, 3, &small_keys);
    assert_eq!(c3.matched_pages, 3);
    assert_eq!(c3.loads.len(), 3);

    // Reuse two local pages and load just the remaining three.
    let ext_keys = [6001, 6002, 6003, 6004, 6005];
    let _ = run_and_seal(&mut router, 4, &ext_keys);
    // Evict all 5 pages from GPU -> HostLocal, then re-seed only first 2 pages into GPU by
    // skipping gather (< 512) on a 2-page prefix so [6001, 6002] live in L1 GPU and [6003..6005] only in L2!
    router.drive_reclaim_chain(
        ReclaimPlan {
            pool: gpu,
            kind: KindId(0),
            target_free: 32,
            max_nodes: 16,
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
    let _ = run_and_seal(&mut router, 5, &ext_keys[..2]);
    let c6 = run_and_seal(&mut router, 6, &ext_keys);
    assert_eq!(c6.matched_pages, 5);
    assert_eq!(c6.loads.len(), 3);

    // Case 4: 8 pages (512 tokens >= 512) in L2 HostLocal -> cross-tier gather executes normally!
    let large_keys = [7001, 7002, 7003, 7004, 7005, 7006, 7007, 7008];
    let _ = run_and_seal(&mut router, 7, &large_keys);
    router.drive_reclaim_chain(
        ReclaimPlan {
            pool: gpu,
            kind: KindId(0),
            target_free: 32,
            max_nodes: 16,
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
    let c8 = run_and_seal(&mut router, 8, &large_keys);
    assert_eq!(
        c8.matched_pages, 8,
        "512-token L2 hit meets threshold and must gather"
    );
    assert_eq!(c8.loads.len(), 8);
}

#[test]
fn least_loaded_preprocess_affinity_is_stable_and_falls_back_on_overload() {
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let mut worker_nodes = Vec::new();
    for i in 0..3 {
        let reg = router
            .register_node(
                RegisterNodeReq {
                    proc_name: format!("pp-node-{i}"),
                    control_ep: "node".into(),
                    link_addr: None,
                    transport_peer_addr: "".into(),
                    host_mem_bytes: 64 << 30,
                    preprocess: Some(PreprocessWorkerInfo {
                        ep_name: "preprocess".into(),
                        models: vec!["test-model".into()],
                        cpu_cores: 16,
                        stash_capacity_bytes: 1 << 30,
                    }),
                    frontier_pools: Vec::new(),
                    host_pools: Vec::new(),
                    replicas: Vec::new(),
                    node_id: None,
                    incarnation: keel_router::IncarnationId::default(),
                    assignment_generation: 0,
                },
                None,
                None,
            )
            .unwrap();
        worker_nodes.push(reg.node_id);
    }

    let req_with_key = |key: u64| LocatePreprocessReq {
        tier: Default::default(),
        model_id: Some("test-model".into()),
        body_bytes: 4096,
        has_media_hint: false,
        affinity_key: Some(key),
        gateway_proc: "gw-ingress".into(),
    };

    // Repeated lookups for the same key deterministically land on the same preferred worker.
    let preferred = router
        .locate_preprocess(&req_with_key(12345))
        .unwrap()
        .worker_node;
    for _ in 0..5 {
        assert_eq!(
            router
                .locate_preprocess(&req_with_key(12345))
                .unwrap()
                .worker_node,
            preferred
        );
    }

    // Light load on preferred (inflight=2 on 16C -> norm=125 <= idle headroom 250) preserves affinity.
    router.apply_heartbeat(&NodeHeartbeatMsg {
        generation: 0,
        group_usage: Vec::new(),
        node_id: preferred,
        preprocess: Some(PreprocessLoadReport {
            headroom: vec![],
            inflight: 2,
            queued_bytes: 8192,
            stash_used_bytes: 0,
            pressure: Default::default(),
        }),
        replicas: Vec::new(),
        incarnation: keel_router::IncarnationId::default(),
        transfer_lanes: Default::default(),
    });
    assert_eq!(
        router
            .locate_preprocess(&req_with_key(12345))
            .unwrap()
            .worker_node,
        preferred
    );

    // Relative overload (> 2x least-loaded peer) triggers smooth fallback to least-loaded worker.
    let other_nodes: Vec<NodeId> = worker_nodes
        .iter()
        .copied()
        .filter(|&n| n != preferred)
        .collect();
    for &n in &other_nodes {
        router.apply_heartbeat(&NodeHeartbeatMsg {
            generation: 0,
            group_usage: Vec::new(),
            node_id: n,
            preprocess: Some(PreprocessLoadReport {
                headroom: vec![],
                inflight: 4, // norm = 250
                queued_bytes: 0,
                stash_used_bytes: 0,
                pressure: Default::default(),
            }),
            replicas: Vec::new(),
            incarnation: keel_router::IncarnationId::default(),
            transfer_lanes: Default::default(),
        });
    }
    router.apply_heartbeat(&NodeHeartbeatMsg {
        generation: 0,
        group_usage: Vec::new(),
        node_id: preferred,
        preprocess: Some(PreprocessLoadReport {
            headroom: vec![],
            inflight: 10, // norm = 625 > 2 * 250
            queued_bytes: 0,
            stash_used_bytes: 0,
            pressure: Default::default(),
        }),
        replicas: Vec::new(),
        incarnation: keel_router::IncarnationId::default(),
        transfer_lanes: Default::default(),
    });
    let fallback = router
        .locate_preprocess(&req_with_key(12345))
        .unwrap()
        .worker_node;
    assert_ne!(fallback, preferred);
    assert!(other_nodes.contains(&fallback));

    // Hard overload (norm >= 1000) also falls back even when peers are busy.
    for &n in &other_nodes {
        router.apply_heartbeat(&NodeHeartbeatMsg {
            generation: 0,
            group_usage: Vec::new(),
            node_id: n,
            preprocess: Some(PreprocessLoadReport {
                headroom: vec![],
                inflight: 12, // norm = 750
                queued_bytes: 0,
                stash_used_bytes: 0,
                pressure: Default::default(),
            }),
            replicas: Vec::new(),
            incarnation: keel_router::IncarnationId::default(),
            transfer_lanes: Default::default(),
        });
    }
    router.apply_heartbeat(&NodeHeartbeatMsg {
        generation: 0,
        group_usage: Vec::new(),
        node_id: preferred,
        preprocess: Some(PreprocessLoadReport {
            headroom: vec![],
            inflight: 16, // norm = 1000 >= hard cap
            queued_bytes: 0,
            stash_used_bytes: 0,
            pressure: Default::default(),
        }),
        replicas: Vec::new(),
        incarnation: keel_router::IncarnationId::default(),
        transfer_lanes: Default::default(),
    });
    let hard_fallback = router
        .locate_preprocess(&req_with_key(12345))
        .unwrap()
        .worker_node;
    assert_ne!(hard_fallback, preferred);
}

#[test]
fn prefill_sched_view_exposes_decode_tier_pressure_and_forwards_directive() {
    use keel_router::{
        CompositePolicy, DecodeTierPressure, PrefillDispatch, PrefillPolicy,
        PrefillRequestDirective, PrefillSchedView,
        defaults::{BaselineDecodePolicy, LeastLoadedPreprocess, LocalityCachePolicy},
    };
    use std::sync::{Arc, Mutex};

    struct InspectingPrefillPolicy {
        observed_tiers: Arc<Mutex<Vec<DecodeTierPressure>>>,
        directive: PrefillRequestDirective,
    }

    impl PrefillPolicy for InspectingPrefillPolicy {
        fn schedule_prefill(&mut self, view: &PrefillSchedView<'_>) -> Vec<PrefillDispatch> {
            *self.observed_tiers.lock().unwrap() = view.decode_tiers.to_vec();
            let Some(rep) = view.replicas.first() else {
                return Vec::new();
            };
            view.queued
                .iter()
                .map(|q| PrefillDispatch {
                    req_id: q.req_id,
                    replica_id: rep.id,
                    max_use_pages: u32::MAX,
                    need_boundary: Vec::new(),
                    snapshots: None,
                    extra_pages: 1,
                    directive: self.directive,
                })
                .collect()
        }
    }

    let observed = Arc::new(Mutex::new(Vec::new()));
    let expected_directive = PrefillRequestDirective {
        cost: keel_scheduling::PrefillCost {
            base_ns: 14000,
            context_ns_per_128k: 900,
        },
        prefill_setup_us: 22000,
        min_chunk_tokens: Some(512),
        max_chunk_tokens: Some(2048),
        handoff_lead_steps: 2,
        ..Default::default()
    };
    let policy = CompositePolicy {
        preprocess: LeastLoadedPreprocess::default(),
        prefill: InspectingPrefillPolicy {
            observed_tiers: observed.clone(),
            directive: expected_directive,
        },
        decode: BaselineDecodePolicy::default(),
        cache: LocalityCachePolicy::default(),
        handoff_lead: keel_router::LeadStepHandoffPolicy::default(),
    };
    let mut router = Router::new(policy, RouterConfig::default());

    let p_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p-node".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.145:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: test_caps("test-model", 8),
                        slots_per_kind: vec![64, 8],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let p_rep = p_reg.replicas[0].replica_id;

    // Two Decode replicas in "fast" (max_seqs=2 each) and one in "batch" (max_seqs=1).
    let d_fast_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "d-fast".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.146:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![
                    ReplicaRegistration::Managed(keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("fast")),
                        ep_name: "df0".into(),
                        capabilities: test_caps("test-model", 2),
                        slots_per_kind: vec![32, 8],
                        exports: Vec::new(),
                    }),
                    ReplicaRegistration::Managed(keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("fast")),
                        ep_name: "df1".into(),
                        capabilities: test_caps("test-model", 2),
                        slots_per_kind: vec![32, 8],
                        exports: Vec::new(),
                    }),
                ],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let d_econ_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "d-econ".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "198.51.100.147:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("batch")),
                        ep_name: "de0".into(),
                        capabilities: test_caps("test-model", 1),
                        slots_per_kind: vec![32, 8],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();

    // Run 2 batch jobs through Prefill: 1 enters TransferringToD (filling batch max_seqs=1),
    // the 2nd remains queued in decode_queue!
    assert!(
        router
            .submit_job(make_job(1, "batch", vec![1; 12], vec![1001, 1002, 1003]))
            .accepted
    );
    assert!(
        router
            .submit_job(make_job(2, "batch", vec![2; 8], vec![2001, 2002]))
            .accepted
    );
    router.step();
    let mut retiring = Vec::new();
    for a in router.take_actions() {
        if let RouterAction::PrepareDecode { cmd, .. } = &a {
            retiring.push((cmd.job.req_id, cmd.lease));
        }
        if let RouterAction::RunPrefill { cmd, .. } = a {
            let sealed = cmd.job.page_keys.iter().map(|&k| (k, Vec::new())).collect();
            router.on_prefill_done(PrefillDoneMsg {
                handoff: HandoffDesc {
                    req_id: cmd.job.req_id,
                    prefill_node: p_reg.node_id,
                    prefill_replica: p_rep,
                    prefill_lease: cmd.lease,
                    first_token: 7,
                    first_token_logprob: None,
                    sealed_pages: cmd.job.page_keys.len() as u32,
                    tail_pages: Vec::new(),
                    state_slots: vec![cmd.private_slots[0]],
                    prompt_usage: PromptUsage::default(),
                },
                sealed,
                error: None,
            });
        }
    }
    // The abandoned D reservation must acknowledge cancellation before
    // the same request can be dispatched for a pull.
    for (req_id, lease) in retiring {
        router.on_finish_lease(FinishLeaseMsg {
            output_keys: Vec::new(),
            outputs: 0,
            req_id,
            lease,
            error: Some("cancelled".into()),
            physical_depth: 0,
            confirmed_tokens: 0,
        });
    }
    router.step();
    let _ = router.take_actions();

    // Heartbeat reports 240 active KV tokens on one "fast" replica.
    router.apply_heartbeat(&NodeHeartbeatMsg {
        generation: 0,
        group_usage: Vec::new(),
        node_id: d_fast_reg.node_id,
        preprocess: None,
        replicas: vec![ReplicaLoadReport {
            replica_id: d_fast_reg.replicas[0].replica_id,
            active_seqs: 0,
            queued_tokens: 0,
            active_kv_tokens: 240,
            free_kv_slots: 0,
            tpot_us: 0,
            healthy: true,
            draining: false,
            sched: Default::default(),
            ..Default::default()
        }],
        incarnation: keel_router::IncarnationId::default(),
        transfer_lanes: Default::default(),
    });

    // Submit a 3rd job and inspect PrefillSchedView.decode_tiers + RunPrefillCmd.directive.
    assert!(
        router
            .submit_job(make_job(3, "fast", vec![3; 4], vec![3001]))
            .accepted
    );
    router.step();
    let actions = router.take_actions();
    let prefill_cmd = actions
        .into_iter()
        .find_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } if cmd.job.req_id == ReqId(3) => Some(cmd),
            _ => None,
        })
        .expect("RunPrefill for req 3");
    assert_eq!(prefill_cmd.directive, expected_directive);

    let tiers = observed.lock().unwrap();
    let econ = tiers
        .iter()
        .find(|t| t.tier == TierId::new("batch"))
        .expect("batch tier pressure");
    assert_eq!(econ.healthy_replicas, 1);
    assert_eq!(econ.max_seqs, 1);
    assert_eq!(econ.active_seqs, 1);
    assert_eq!(econ.queued_jobs, 1);
    assert_eq!(econ.reserved_kv_tokens, 12);
    assert!(econ.total_free_kv_slots < 32);

    let fast = tiers
        .iter()
        .find(|t| t.tier == TierId::new("fast"))
        .expect("fast tier pressure");
    assert_eq!(fast.healthy_replicas, 2);
    assert_eq!(fast.max_seqs, 4);
    assert_eq!(fast.queued_jobs, 0);
    assert_eq!(fast.active_kv_tokens, 240);
    assert_eq!(fast.total_free_kv_slots, 64);
    let _ = d_econ_reg;
}

#[test]
fn baseline_decode_policy_respects_max_seqs_balances_kv_tokens_and_prefers_local_prefix() {
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let caps_p = test_caps("test-model", 16);
    let caps_d = test_caps("test-model", 2);

    let p_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p-node".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "203.0.113.1:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps_p,
                        slots_per_kind: vec![128, 16],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let p_rep = p_reg.replicas[0].replica_id;

    let d1_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "d1-node".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "203.0.113.2:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("fast")),
                        ep_name: "d1".into(),
                        capabilities: caps_d.clone(),
                        slots_per_kind: vec![64, 8],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let d1 = d1_reg.replicas[0].replica_id;

    let d2_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "d2-node".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "203.0.113.3:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("fast")),
                        ep_name: "d2".into(),
                        capabilities: caps_d,
                        slots_per_kind: vec![64, 8],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let d2 = d2_reg.replicas[0].replica_id;

    let finish_prefill = |router: &mut Router<_>, req_id: u64, tokens: usize, keys: &[u128]| {
        assert!(
            router
                .submit_job(make_job(req_id, "fast", vec![1; tokens], keys.to_vec()))
                .accepted
        );
        router.step();
        let actions = router.take_actions();
        let prepared = actions.iter().find_map(|a| match a {
            RouterAction::PrepareDecode { cmd, .. } => Some(cmd.lease),
            _ => None,
        });
        let cmd = actions
            .into_iter()
            .find_map(|a| match a {
                RouterAction::RunPrefill { cmd, .. } if cmd.job.req_id == ReqId(req_id) => {
                    Some(cmd)
                }
                _ => None,
            })
            .expect("RunPrefill");
        let sealed = cmd.job.page_keys.iter().map(|&k| (k, Vec::new())).collect();
        router.on_prefill_done(PrefillDoneMsg {
            handoff: HandoffDesc {
                req_id: ReqId(req_id),
                prefill_node: p_reg.node_id,
                prefill_replica: p_rep,
                prefill_lease: cmd.lease,
                first_token: 9,
                first_token_logprob: None,
                sealed_pages: cmd.job.page_keys.len() as u32,
                tail_pages: Vec::new(),
                state_slots: vec![cmd.private_slots[0]],
                prompt_usage: PromptUsage::default(),
            },
            sealed,
            error: None,
        });
        if let Some(lease) = prepared {
            router.step();
            assert!(router.take_actions().iter().all(|a| !matches!(a, RouterAction::StartDecode { cmd, .. } if cmd.job.req_id == ReqId(req_id))));
            router.on_finish_lease(FinishLeaseMsg {
                output_keys: Vec::new(),
                outputs: 0,
                req_id: ReqId(req_id),
                lease,
                error: Some("cancelled".into()),
                physical_depth: 0,
                confirmed_tokens: 0,
            });
        }
    };

    // Part A: KV-token load balancing + max_seqs enforcement without waiting for heartbeats.
    // Req 1 (40 tokens) -> d1 (d1 effective_kv=40, seqs=1).
    finish_prefill(
        &mut router,
        1,
        40,
        &[101, 102, 103, 104, 105, 106, 107, 108, 109, 110],
    );
    router.step();
    let c1 = match router.take_actions().pop().unwrap() {
        RouterAction::StartDecode { cmd, .. } => cmd,
        other => panic!("unexpected {other:?}"),
    };
    assert_eq!(c1.replica_id, d1);
    assert_eq!(router.cluster().replica(d1).unwrap().reserved_kv_tokens, 40);

    // Req 2 (8 tokens) -> d2 (d2 effective_kv=8, seqs=1).
    finish_prefill(&mut router, 2, 8, &[201, 202]);
    router.step();
    let c2 = match router.take_actions().pop().unwrap() {
        RouterAction::StartDecode { cmd, .. } => cmd,
        other => panic!("unexpected {other:?}"),
    };
    assert_eq!(c2.replica_id, d2);
    assert_eq!(router.cluster().replica(d2).unwrap().reserved_kv_tokens, 8);

    // Req 3 (8 tokens) -> d2 again because d2 has effective_kv=8 < d1's 40! Now d2 hits max_seqs=2.
    finish_prefill(&mut router, 3, 8, &[301, 302]);
    router.step();
    let c3 = match router.take_actions().pop().unwrap() {
        RouterAction::StartDecode { cmd, .. } => cmd,
        other => panic!("unexpected {other:?}"),
    };
    assert_eq!(c3.replica_id, d2);
    assert_eq!(
        router.cluster().replica(d2).unwrap().effective_kv_tokens(),
        16
    );
    assert_eq!(router.cluster().replica(d2).unwrap().effective_seqs(), 2);

    // Req 4 (8 tokens) -> d2 is at max_seqs=2, so MUST route to d1!
    finish_prefill(&mut router, 4, 8, &[401, 402]);
    router.step();
    let c4 = match router.take_actions().pop().unwrap() {
        RouterAction::StartDecode { cmd, .. } => cmd,
        other => panic!("unexpected {other:?}"),
    };
    assert_eq!(c4.replica_id, d1);
    assert_eq!(
        router.cluster().replica(d1).unwrap().effective_kv_tokens(),
        48
    );
    assert_eq!(router.cluster().replica(d1).unwrap().effective_seqs(), 2);

    // Req 5 -> both d1 and d2 are at max_seqs=2, must wait in decode_queue.
    finish_prefill(&mut router, 5, 8, &[501, 502]);
    router.step();
    assert!(router.take_actions().is_empty());
    assert_eq!(router.decode_queue_len(), 1);

    // Verify KV_LOADED moves reserved_kv_tokens -> active_kv_tokens, heartbeat calibrates,
    // and FINISH_LEASE decrements cleanly.
    for c in [&c1, &c2, &c3, &c4] {
        router.on_kv_loaded(KvLoadedMsg {
            req_id: c.job.req_id,
            ticket: c.load_ticket,
            handoff: Some(keel_engine_protocol::TransferId(c.lease.0)),
            ok: true,
            error: None,
        });
    }
    assert_eq!(router.cluster().replica(d1).unwrap().reserved_kv_tokens, 0);
    assert_eq!(
        router.cluster().replica(d1).unwrap().load.active_kv_tokens,
        48
    );
    router.apply_heartbeat(&NodeHeartbeatMsg {
        generation: 0,
        group_usage: Vec::new(),
        node_id: d1_reg.node_id,
        preprocess: None,
        replicas: vec![ReplicaLoadReport {
            replica_id: d1,
            active_seqs: 0,
            queued_tokens: 0,
            active_kv_tokens: 60, // calibrated with generated tokens
            free_kv_slots: 0,
            tpot_us: 0,
            healthy: true,
            draining: false,
            sched: Default::default(),
            ..Default::default()
        }],
        incarnation: keel_router::IncarnationId::default(),
        transfer_lanes: Default::default(),
    });
    assert_eq!(
        router.cluster().replica(d1).unwrap().effective_kv_tokens(),
        60
    );

    // Finish all active decodes (and drain req 5).
    for c in [c1, c2, c3, c4] {
        router.on_finish_lease(FinishLeaseMsg {
            output_keys: Vec::new(),
            outputs: 0,
            req_id: c.job.req_id,
            lease: c.lease,
            error: None,
            physical_depth: 0,
            confirmed_tokens: 0,
        });
    }
    router.step();
    let c5 = match router.take_actions().pop().unwrap() {
        RouterAction::StartDecode { cmd, .. } => cmd,
        other => panic!("unexpected {other:?}"),
    };
    router.on_kv_loaded(KvLoadedMsg {
        req_id: c5.job.req_id,
        ticket: c5.load_ticket,
        handoff: Some(keel_engine_protocol::TransferId(c5.lease.0)),
        ok: true,
        error: None,
    });
    router.on_finish_lease(FinishLeaseMsg {
        output_keys: Vec::new(),
        outputs: 0,
        req_id: c5.job.req_id,
        lease: c5.lease,
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    // Reset d1's heartbeat-calibrated residual generated tokens to 0 so both d1 and d2 are idle.
    for (node_id, rep_id) in [(d1_reg.node_id, d1), (d2_reg.node_id, d2)] {
        router.apply_heartbeat(&NodeHeartbeatMsg {
            generation: 0,
            group_usage: Vec::new(),
            node_id,
            preprocess: None,
            replicas: vec![ReplicaLoadReport {
                replica_id: rep_id,
                active_seqs: 0,
                queued_tokens: 0,
                active_kv_tokens: 0,
                free_kv_slots: 0,
                tpot_us: 0,
                healthy: true,
                draining: false,
                sched: Default::default(),
                ..Default::default()
            }],
            incarnation: keel_router::IncarnationId::default(),
            transfer_lanes: Default::default(),
        });
    }
    assert_eq!(
        router.cluster().replica(d1).unwrap().effective_kv_tokens(),
        0
    );
    assert_eq!(
        router.cluster().replica(d2).unwrap().effective_kv_tokens(),
        0
    );

    // Part B: Local prefix residency tie-break.
    // d2 already holds sealed pages [201, 202] from req 2 in its GPU workspace, while d1 does not.
    // When both d1 and d2 are idle (effective_kv_tokens=0, effective_seqs=0), a new request
    // sharing prefix [201, 202] must prefer d2 over d1 despite d1.id < d2.id.
    assert!(
        router
            .submit_job(make_job(6, "fast", vec![1; 8], vec![201, 202]))
            .accepted
    );
    let dispatch = dispatch_with_worker_lead(&mut router);
    // Check locality at selection time. A duplicate seal on P transfers
    // ownership, and the D reader retires when its preparation is cancelled.
    let prepared = dispatch
        .into_iter()
        .find_map(|a| match a {
            RouterAction::PrepareDecode { cmd, .. } => Some(cmd),
            _ => None,
        })
        .expect("prefix-aware Decode binding");
    assert_eq!(
        prepared.replica_id, d2,
        "equal-load decode replicas must prefer the one with cached local prefix pages"
    );
    assert_eq!(prepared.matched_pages, 2);
    router.cancel_job(ReqId(6));
    router.on_finish_lease(FinishLeaseMsg {
        output_keys: Vec::new(),
        outputs: 0,
        req_id: ReqId(6),
        lease: prepared.lease,
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    router.on_finish_lease(FinishLeaseMsg {
        output_keys: Vec::new(),
        outputs: 0,
        req_id: ReqId(6),
        lease: prepared.prefill_lease,
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    assert!(!router.contains_request(ReqId(6)));
}

#[test]
fn update_replica_prefill_assembly_emits_and_delivers_sched_params() {
    use keel_router::wire::UPDATE_REPLICA_SCHED_PARAMS;
    use keel_router::{PrefillAssemblyConfig, ReplicaId};

    let link = Link::new(LinkConfig {
        name: "sched-params-test".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    router_ep.watch(Watch::All);
    let mut node_ep = link.endpoint("node", EndpointOpts::default()).unwrap();
    let router_addr = router_ep.addr();
    let mut router_svc = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );

    let cfg = PrefillAssemblyConfig {
        cost_exponent: 0.25,
        planning_horizon_steps: 6,
        min_chunk_tokens: 256,
        max_concurrent_prefills: 4,
    };
    assert!(
        !router_svc
            .router_mut()
            .update_replica_prefill_assembly(ReplicaId(999), cfg),
        "unknown replica must return false"
    );

    let reg_call = node_ep
        .call(
            router_addr,
            &REGISTER_NODE,
            RegisterNodeReq {
                proc_name: "sched-params-test".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "".into(),
                host_mem_bytes: 32 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: test_caps("test-model", 4),
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            CallOpts::default(),
        )
        .unwrap();
    link.poll();
    router_svc.poll();
    link.poll();
    let reg_reply = match node_ep.poll().expect("reg reply") {
        Incoming::Reply { call, result } => {
            assert_eq!(call, reg_call);
            result.unwrap().take(&REGISTER_NODE).unwrap()
        }
        other => panic!("unexpected {other:?}"),
    };
    let p_rep = reg_reply.replicas[0].replica_id;

    assert!(
        router_svc
            .router_mut()
            .update_replica_prefill_assembly(p_rep, cfg)
    );
    router_svc.poll();
    link.poll();

    let received = match node_ep.poll().expect("update sched params") {
        Incoming::Message(env) if env.method() == UPDATE_REPLICA_SCHED_PARAMS.id() => {
            env.take(&UPDATE_REPLICA_SCHED_PARAMS).unwrap()
        }
        other => panic!("expected UPDATE_REPLICA_SCHED_PARAMS, got {other:?}"),
    };
    assert_eq!(received.replica_id, p_rep);
    assert_eq!(received.prefill_assembly, Some(cfg));
}

#[test]
fn handoff_lead_policy_enforces_invariant_and_modes() {
    // 1. Invariant: select_lead_steps >= transfer_lead_steps must hold.
    let panicked = std::panic::catch_unwind(|| LeadStepHandoffPolicy::new(1, 2)).is_err();
    assert!(
        panicked,
        "LeadStepHandoffPolicy::new must panic when select_lead_steps < transfer_lead_steps"
    );

    let post = LeadStepHandoffPolicy::post_prefill();
    assert_eq!(post.select_lead_steps(), 0);
    let tier = TierId::new("fast");
    let view_unbound = PrefillProgressView {
        req_id: ReqId(1),
        model_id: "test-model",
        tier: &tier,
        prompt_tokens: 20,
        computed_tokens: 12,
        remaining_tokens: 8,
        ready_full_pages: 3,
        transferred_pages: 0,
        remaining_steps_est: 1,
        selected_decode: None,
    };
    assert_eq!(
        post.should_select_decode(&view_unbound),
        DecodeSelectAction::Defer
    );
    let view_bound = PrefillProgressView {
        selected_decode: Some(ReplicaId(2)),
        ..view_unbound
    };
    assert_eq!(
        post.plan_pre_transfer(&view_bound),
        PreTransferAction::Defer
    );

    // 2. Default (1, 1) mode on a multi-step long prompt:
    //    - drive_prefill sets directive.handoff_lead_steps = 1 without early binding;
    //    - PREFILL_LEAD_TRIGGER at remaining_steps_est == 2 defers;
    //    - PREFILL_LEAD_TRIGGER at remaining_steps_est == 1 binds D and plans pre-transfer;
    //    - PREFILL_HANDOFF_SENT immediately seals pages and releases prefill_lease before D finishes.
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let mut p_caps = test_caps("test-model", 4);
    p_caps.max_batch_tokens = 8;
    let d_caps = test_caps("test-model", 4);

    let p_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p-lead-node".into(),
                control_ep: "node-p".into(),
                link_addr: None,
                transport_peer_addr: "203.0.113.1:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: p_caps,
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let d_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "d-lead-node".into(),
                control_ep: "node-d".into(),
                link_addr: Some("tcp:203.0.113.2:7000".into()),
                transport_peer_addr: "203.0.113.2:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("fast")),
                        ep_name: "d0".into(),
                        capabilities: d_caps,
                        slots_per_kind: vec![24, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let p_rep = p_reg.replicas[0].replica_id;
    let p_pool = p_reg.replicas[0].workspace().unwrap().workspace_pool;
    let d_rep = d_reg.replicas[0].replica_id;

    let initial_p_avail = router.cache().pool_available_min(p_pool).unwrap();
    assert_eq!(initial_p_avail, 16);

    // 20-token prompt (5 full pages) with max_batch_tokens=8 -> remaining_steps_est = 3 (> 1).
    let job = make_job(10, "fast", vec![1; 20], vec![101, 102, 103, 104, 105]);
    assert!(router.submit_job(job).accepted);
    router.step();
    let actions = router.take_actions();
    assert_eq!(
        actions.len(),
        1,
        "multi-step prompt must not bind D on dispatch"
    );
    let run_cmd = match &actions[0] {
        RouterAction::RunPrefill { cmd, .. } => cmd.clone(),
        other => panic!("expected RunPrefill, got {other:?}"),
    };
    assert_eq!(run_cmd.directive.handoff_lead_steps, 1);
    assert!(
        router.cache().pool_available_min(p_pool).unwrap() < initial_p_avail,
        "prefill lease should pin P workspace slots"
    );

    router.on_prefill_lead_trigger(PrefillLeadTriggerMsg {
        prefill_lease: keel_router::LeaseId(run_cmd.lease.0 + 1),
        req_id: ReqId(10),
        replica_id: p_rep,
        computed_tokens: 12,
        remaining_tokens: 8,
        ready_full_pages: 3,
        remaining_steps_est: 1,
    });
    assert!(router.take_actions().is_empty());
    // Trigger with remaining_steps_est = 2 -> still deferred.
    router.on_prefill_lead_trigger(PrefillLeadTriggerMsg {
        prefill_lease: run_cmd.lease,
        req_id: ReqId(10),
        replica_id: p_rep,
        computed_tokens: 8,
        remaining_tokens: 12,
        ready_full_pages: 2,
        remaining_steps_est: 2,
    });
    assert!(router.take_actions().is_empty());
    assert_eq!(router.cluster().replica(d_rep).unwrap().reserved_seqs, 0);

    // Trigger with remaining_steps_est = 1, ready_full_pages = 3 -> binds D + plans pre-transfer.
    router.on_prefill_lead_trigger(PrefillLeadTriggerMsg {
        prefill_lease: run_cmd.lease,
        req_id: ReqId(10),
        replica_id: p_rep,
        computed_tokens: 12,
        remaining_tokens: 8,
        ready_full_pages: 3,
        remaining_steps_est: 1,
    });
    let bind_actions = router.take_actions();
    assert_eq!(bind_actions.len(), 2);
    let prep_cmd = match &bind_actions[0] {
        RouterAction::PrepareDecode { node_id, cmd } => {
            assert_eq!(*node_id, d_reg.node_id);
            cmd.clone()
        }
        other => panic!("expected PrepareDecode, got {other:?}"),
    };
    let bind_cmd = match &bind_actions[1] {
        RouterAction::BindDecodeTarget { node_id, cmd } => {
            assert_eq!(*node_id, p_reg.node_id);
            cmd.clone()
        }
        other => panic!("expected BindDecodeTarget, got {other:?}"),
    };
    assert_eq!(bind_cmd.decode_replica, d_rep);
    assert_eq!(bind_cmd.decode_ep, "node-d");
    assert_eq!(
        bind_cmd.decode_link_addr.as_deref(),
        Some("tcp:203.0.113.2:7000")
    );
    assert_eq!(bind_cmd.decode_lease, prep_cmd.lease);
    assert_eq!(bind_cmd.skip_pages, 0);
    assert_eq!(bind_cmd.pre_transfer_up_to, 3);
    assert_eq!(router.cluster().replica(d_rep).unwrap().reserved_seqs, 1);
    assert_eq!(
        router.cluster().replica(d_rep).unwrap().reserved_kv_tokens,
        20
    );

    // PREFILL_HANDOFF_SENT seals prompt pages and releases prefill_lease immediately while D is still decoding.
    router.on_prefill_handoff_sent(PrefillHandoffSentMsg {
        manifest: [0; 32],
        req_id: ReqId(10),
        prefill_lease: run_cmd.lease,
        decode_lease: prep_cmd.lease,
        sealed: vec![
            (PageKey(101), Vec::new()),
            (PageKey(102), Vec::new()),
            (PageKey(103), Vec::new()),
            (PageKey(104), Vec::new()),
            (PageKey(105), Vec::new()),
        ],
        sealed_pages: 5,
        ok: true,
        error: None,
        relay_commit: None,
    });
    assert_eq!(router.cluster().replica(p_rep).unwrap().load.active_seqs, 0);
    assert_eq!(router.cluster().replica(d_rep).unwrap().reserved_seqs, 0);
    assert_eq!(router.cluster().replica(d_rep).unwrap().load.active_seqs, 1);
    assert_eq!(
        router
            .cluster()
            .replica(d_rep)
            .unwrap()
            .load
            .active_kv_tokens,
        20
    );
    // All prompt pages now belong to D. P releases even the sealed slots.
    assert_eq!(router.cache().pool_available_min(p_pool).unwrap(), 16);

    router.on_finish_lease(FinishLeaseMsg {
        output_keys: Vec::new(),
        outputs: 0,
        req_id: ReqId(10),
        lease: prep_cmd.lease,
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    assert_eq!(router.active_count(), 0);
    assert_eq!(router.cluster().replica(d_rep).unwrap().load.active_seqs, 0);
}

#[test]
fn short_prompt_binds_decode_after_worker_reports_final_chunk() {
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let caps = test_caps("test-model", 4);

    let p_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p-short-node".into(),
                control_ep: "node-p".into(),
                link_addr: None,
                transport_peer_addr: "203.0.113.17:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![16, 4],
                        exports: vec![RegionExport {
                            mapping_generation: 0,
                            incarnation: 1,
                            generation: 1,
                            region: RegionId(0),
                            node: NodeId(0),
                            kind: KindId(0),
                            rank: 0,
                            slots: 16,
                            parts: vec![PartWire {
                                base: 0,
                                stride: 1024,
                                len: 1024,
                            }],
                            sharding: Vec::new(),
                            transport_desc: vec![1, 2, 3],
                        }],
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let d_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "d-short-node".into(),
                control_ep: "node-d".into(),
                link_addr: Some("tcp:203.0.113.18:7001".into()),
                transport_peer_addr: "203.0.113.18:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("fast")),
                        ep_name: "d0".into(),
                        capabilities: caps,
                        slots_per_kind: vec![16, 4],
                        exports: vec![
                            RegionExport {
                                mapping_generation: 0,
                                incarnation: 1,
                                generation: 1,
                                region: RegionId(0),
                                node: NodeId(0),
                                kind: KindId(0),
                                rank: 0,
                                slots: 16,
                                parts: vec![PartWire {
                                    base: 0,
                                    stride: 1024,
                                    len: 1024,
                                }],
                                sharding: Vec::new(),
                                transport_desc: vec![4, 5, 6],
                            },
                            RegionExport {
                                mapping_generation: 0,
                                incarnation: 1,
                                generation: 1,
                                region: RegionId(0),
                                node: NodeId(0),
                                kind: KindId(1),
                                rank: 0,
                                slots: 4,
                                parts: vec![PartWire {
                                    base: 0,
                                    stride: 256,
                                    len: 256,
                                }],
                                sharding: Vec::new(),
                                transport_desc: vec![7, 8, 9],
                            },
                        ],
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let d_rep = d_reg.replicas[0].replica_id;

    // 6-token short prompt (1 full page + 2 tail tokens) is ready for its final local chunk.
    let job = make_job(20, "fast", vec![1, 2, 3, 4, 5, 6], vec![201]);
    assert!(router.submit_job(job).accepted);
    let dispatch = dispatch_with_worker_lead(&mut router);

    let actions = dispatch;
    assert_eq!(actions.len(), 3, "worker progress must bind both endpoints");
    let run_cmd = match &actions[0] {
        RouterAction::RunPrefill { node_id, cmd } => {
            assert_eq!(*node_id, p_reg.node_id);
            cmd.clone()
        }
        other => panic!("expected RunPrefill, got {other:?}"),
    };
    let prep_cmd = match &actions[1] {
        RouterAction::PrepareDecode { node_id, cmd } => {
            assert_eq!(*node_id, d_reg.node_id);
            cmd.clone()
        }
        other => panic!("expected PrepareDecode, got {other:?}"),
    };
    let bind_cmd = match &actions[2] {
        RouterAction::BindDecodeTarget { node_id, cmd } => {
            assert_eq!(*node_id, p_reg.node_id);
            cmd.clone()
        }
        other => panic!("expected BindDecodeTarget, got {other:?}"),
    };
    assert_eq!(run_cmd.directive.handoff_lead_steps, 1);
    assert_eq!(prep_cmd.replica_id, d_rep);
    assert_eq!(bind_cmd.decode_lease, prep_cmd.lease);
    assert_eq!(bind_cmd.skip_pages, 0);
    assert_eq!(bind_cmd.tail_slots.len(), 1);
    assert_eq!(bind_cmd.state_slots.len(), 1);
    assert_eq!(
        bind_cmd.region_exports.len(),
        2,
        "BindDecodeTarget must carry incremental remote D region exports for P-Push"
    );
    assert_eq!(
        bind_cmd.peer_addrs,
        vec![(d_reg.node_id, "203.0.113.18:9000".to_string())]
    );
    assert_eq!(router.cluster().replica(d_rep).unwrap().reserved_seqs, 1);
}

#[test]
fn lead_bind_falls_back_to_post_prefill_queue_when_decode_saturated() {
    let mut policy = default_policy();
    policy.decode.offload_wait_threshold = Duration::ZERO;
    let mut router = Router::new(policy, RouterConfig::default());

    let p_caps = test_caps("test-model", 4);
    let d_caps = test_caps("test-model", 1); // Only 1 Decode seq slot!
    let domain = CacheDomain::from_capabilities(&p_caps);

    let p_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p-sat-node".into(),
                control_ep: "node-p".into(),
                link_addr: None,
                transport_peer_addr: "203.0.113.33:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: vec![HostPoolRegistration {
                    tier: CacheTier::HostLocal,
                    domain,
                    slots_per_kind: vec![(KindId(0), 16)],
                    exports: Vec::new(),
                    handoff_staging_slots: 2,
                    staging_exports: Vec::new(),
                    scope: keel_router::StorageScope::Local,
                }],
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: p_caps,
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let d_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "d-sat-node".into(),
                control_ep: "node-d".into(),
                link_addr: None,
                transport_peer_addr: "203.0.113.34:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("fast")),
                        ep_name: "d0".into(),
                        capabilities: d_caps,
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let p_rep = p_reg.replicas[0].replica_id;
    let d_rep = d_reg.replicas[0].replica_id;

    // Request 1 occupies the sole Decode slot via fast-path bind.
    assert!(
        router
            .submit_job(make_job(1, "fast", vec![1; 6], vec![301]))
            .accepted
    );
    let a1 = dispatch_with_worker_lead(&mut router);
    assert_eq!(a1.len(), 3);
    let r1_p_lease = match &a1[0] {
        RouterAction::RunPrefill { cmd, .. } => cmd.lease,
        other => panic!("unexpected {other:?}"),
    };
    let r1_d_lease = match &a1[1] {
        RouterAction::PrepareDecode { cmd, .. } => cmd.lease,
        other => panic!("unexpected {other:?}"),
    };
    assert_eq!(router.cluster().replica(d_rep).unwrap().effective_seqs(), 1);

    // Request 2 arrives while D is saturated: must NOT block P and must NOT emit PrepareDecode/BindDecodeTarget.
    assert!(
        router
            .submit_job(make_job(2, "fast", vec![2; 6], vec![302]))
            .accepted
    );
    router.step();
    let a2 = router.take_actions();
    assert_eq!(
        a2.len(),
        1,
        "saturated Decode tier must fall back without blocking P dispatch"
    );
    let r2_p = match &a2[0] {
        RouterAction::RunPrefill { cmd, .. } => cmd.clone(),
        other => panic!("expected RunPrefill, got {other:?}"),
    };

    // Lead trigger while D is still saturated also cleanly defers.
    router.on_prefill_lead_trigger(PrefillLeadTriggerMsg {
        prefill_lease: r2_p.lease,
        req_id: ReqId(2),
        replica_id: p_rep,
        computed_tokens: 4,
        remaining_tokens: 2,
        ready_full_pages: 1,
        remaining_steps_est: 1,
    });
    assert!(router.take_actions().is_empty());

    // Request 2 finishes Prefill -> enters decode_queue -> triggers OffloadHandoff!
    router.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: ReqId(2),
            prefill_node: p_reg.node_id,
            prefill_replica: p_rep,
            prefill_lease: r2_p.lease,
            first_token: 55,
            first_token_logprob: None,
            sealed_pages: 1,
            tail_pages: vec![(KindId(0), r2_p.page_tables[0].1[1])],
            state_slots: vec![r2_p.private_slots[0]],
            prompt_usage: PromptUsage {
                prompt_tokens: 6,
                cached_tokens: 0,
                best_candidate_tokens: 0,
                physical_hit_pages: 0,
                history_tokens: None,
                continuation: None,
            },
        },
        sealed: vec![(PageKey(302), Vec::new())],
        error: None,
    });
    assert_eq!(router.decode_queue_len(), 1);

    router.step();
    let offload_actions = router.take_actions();
    let offload_ticket = match &offload_actions[0] {
        RouterAction::OffloadHandoff { cmd, .. } => {
            assert_eq!(cmd.req_id, ReqId(2));
            cmd.ticket
        }
        other => panic!("expected OffloadHandoff fallback, got {other:?}"),
    };
    router.on_handoff_offloaded(HandoffOffloadedMsg {
        req_id: ReqId(2),
        ticket: offload_ticket,
        ok: true,
    });

    // Free Request 1 on P and D -> Request 2 now dispatches from decode_queue via StartDecode!
    router.on_prefill_handoff_sent(PrefillHandoffSentMsg {
        manifest: [0; 32],
        req_id: ReqId(1),
        prefill_lease: r1_p_lease,
        decode_lease: r1_d_lease,
        sealed: vec![(PageKey(301), Vec::new())],
        sealed_pages: 1,
        ok: true,
        error: None,
        relay_commit: None,
    });
    router.on_finish_lease(FinishLeaseMsg {
        output_keys: Vec::new(),
        outputs: 0,
        req_id: ReqId(1),
        lease: r1_d_lease,
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    });

    router.step();
    let start_actions = router.take_actions();
    assert_eq!(start_actions.len(), 1);
    match &start_actions[0] {
        RouterAction::StartDecode { cmd, .. } => {
            assert_eq!(cmd.job.req_id, ReqId(2));
            assert_eq!(cmd.replica_id, d_rep);
        }
        other => panic!("expected StartDecode for fallback job, got {other:?}"),
    }
}

#[test]
fn prefilling_bound_cancel_and_node_down_respect_dma_fence() {
    let caps = test_caps("test-model", 4);

    // --- Part A: Cancel in PrefillingBound holds both leases until P confirms DMA fence ---
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let p_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p-fence".into(),
                control_ep: "node-p".into(),
                link_addr: None,
                transport_peer_addr: "203.0.113.49:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let d_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "d-fence".into(),
                control_ep: "node-d".into(),
                link_addr: None,
                transport_peer_addr: "203.0.113.50:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("fast")),
                        ep_name: "d0".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let p_pool = p_reg.replicas[0].workspace().unwrap().workspace_pool;
    let d_pool = d_reg.replicas[0].workspace().unwrap().workspace_pool;
    let p_rep = p_reg.replicas[0].replica_id;
    let d_rep = d_reg.replicas[0].replica_id;

    assert!(
        router
            .submit_job(make_job(1, "fast", vec![1; 6], vec![401]))
            .accepted
    );
    let actions = dispatch_with_worker_lead(&mut router);
    let p_lease = match &actions[0] {
        RouterAction::RunPrefill { cmd, .. } => cmd.lease,
        other => panic!("unexpected {other:?}"),
    };
    let d_lease = match &actions[1] {
        RouterAction::PrepareDecode { cmd, .. } => cmd.lease,
        other => panic!("unexpected {other:?}"),
    };
    let p_avail_busy = router.cache().pool_available_min(p_pool).unwrap();
    let d_avail_busy = router.cache().pool_available_min(d_pool).unwrap();
    assert!(p_avail_busy < 16 && d_avail_busy < 16);

    router.cancel_job(ReqId(1));
    let cancel_actions = router.take_actions();
    assert!(cancel_actions.iter().any(|a| matches!(
        a,
        RouterAction::CancelOnNode { node_id, msg } if *node_id == p_reg.node_id && msg.req_id == ReqId(1)
    )));
    assert!(cancel_actions.iter().any(|a| matches!(
        a,
        RouterAction::CancelOnNode { node_id, msg } if *node_id == d_reg.node_id && msg.req_id == ReqId(1)
    )));
    assert_eq!(router.cluster().replica(p_rep).unwrap().load.active_seqs, 0);
    assert_eq!(router.cluster().replica(d_rep).unwrap().reserved_seqs, 0);
    // Both leases remain pinned before DMA fence completes.
    assert_eq!(
        router.cache().pool_available_min(p_pool).unwrap(),
        p_avail_busy
    );
    assert_eq!(
        router.cache().pool_available_min(d_pool).unwrap(),
        d_avail_busy
    );

    // Even if D replies FINISH_LEASE first, D's slots stay fenced until P confirms DMA stop!
    router.on_finish_lease(FinishLeaseMsg {
        output_keys: Vec::new(),
        outputs: 0,
        req_id: ReqId(1),
        lease: d_lease,
        error: Some("cancelled".into()),
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    assert_eq!(
        router.cache().pool_available_min(d_pool).unwrap(),
        d_avail_busy,
        "decode_lease must stay fenced while P-Push DMA may still be in flight"
    );

    // Once P confirms PREFILL_HANDOFF_SENT { ok: false }, both P and D leases release cleanly!
    router.on_prefill_handoff_sent(PrefillHandoffSentMsg {
        manifest: [0; 32],
        req_id: ReqId(1),
        prefill_lease: p_lease,
        decode_lease: d_lease,
        sealed: Vec::new(),
        sealed_pages: 0,
        ok: false,
        error: Some("cancelled".into()),
        relay_commit: None,
    });
    assert_eq!(router.cache().pool_available_min(p_pool).unwrap(), 16);
    assert_eq!(router.cache().pool_available_min(d_pool).unwrap(), 16);
    assert_eq!(router.active_count(), 0);

    // --- Part B: P node down during PrefillingBound cancels D and holds decode_lease until D confirms ---
    assert!(
        router
            .submit_job(make_job(2, "fast", vec![2; 6], vec![402]))
            .accepted
    );
    let actions2 = dispatch_with_worker_lead(&mut router);
    let d_lease2 = match &actions2[1] {
        RouterAction::PrepareDecode { cmd, .. } => cmd.lease,
        other => panic!("unexpected {other:?}"),
    };
    let d_avail_busy2 = router.cache().pool_available_min(d_pool).unwrap();
    router.on_node_down(p_reg.node_id);
    let down_p_actions = router.take_actions();
    assert!(down_p_actions.iter().any(|a| matches!(
        a,
        RouterAction::CancelOnNode { node_id, msg } if *node_id == d_reg.node_id && msg.req_id == ReqId(2)
    )));
    assert!(down_p_actions.iter().any(|a| matches!(
        a,
        RouterAction::JobFailed { msg, .. } if msg.req_id == ReqId(2) && msg.error.http_status() == 503
    )));
    assert_eq!(router.cluster().replica(d_rep).unwrap().reserved_seqs, 0);
    assert_eq!(
        router.cache().pool_available_min(d_pool).unwrap(),
        d_avail_busy2
    );
    router.on_finish_lease(FinishLeaseMsg {
        output_keys: Vec::new(),
        outputs: 0,
        req_id: ReqId(2),
        lease: d_lease2,
        error: Some("cancelled".into()),
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    assert_eq!(
        router.cache().pool_available_min(d_pool).unwrap(),
        d_avail_busy2
    );
    assert!(router.confirm_io_stopped(router.fence_target(p_reg.node_id).unwrap()));
    assert_eq!(router.cache().pool_available_min(d_pool).unwrap(), 16);
    assert_eq!(router.active_count(), 0);

    // --- Part C: D node down during PrefillingBound cancels P and holds prefill_lease until P confirms ---
    let mut router_c = Router::new(default_policy(), RouterConfig::default());
    let p_reg_c = router_c
        .register_node(
            RegisterNodeReq {
                proc_name: "p-fence-c".into(),
                control_ep: "node-p".into(),
                link_addr: None,
                transport_peer_addr: "203.0.113.65:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let d_reg_c = router_c
        .register_node(
            RegisterNodeReq {
                proc_name: "d-fence-c".into(),
                control_ep: "node-d".into(),
                link_addr: None,
                transport_peer_addr: "203.0.113.66:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("fast")),
                        ep_name: "d0".into(),
                        capabilities: caps,
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let p_pool_c = p_reg_c.replicas[0].workspace().unwrap().workspace_pool;
    let p_rep_c = p_reg_c.replicas[0].replica_id;
    assert!(
        router_c
            .submit_job(make_job(3, "fast", vec![3; 6], vec![403]))
            .accepted
    );
    let actions3 = dispatch_with_worker_lead(&mut router_c);
    let p_lease3 = match &actions3[0] {
        RouterAction::RunPrefill { cmd, .. } => cmd.lease,
        other => panic!("unexpected {other:?}"),
    };
    let d_lease3 = match &actions3[1] {
        RouterAction::PrepareDecode { cmd, .. } => cmd.lease,
        other => panic!("unexpected {other:?}"),
    };
    let p_avail_busy3 = router_c.cache().pool_available_min(p_pool_c).unwrap();
    router_c.on_node_down(d_reg_c.node_id);
    let down_d_actions = router_c.take_actions();
    assert!(down_d_actions.iter().any(|a| matches!(
        a,
        RouterAction::CancelOnNode { node_id, msg } if *node_id == p_reg_c.node_id && msg.req_id == ReqId(3)
    )));
    assert!(down_d_actions.iter().any(|a| matches!(
        a,
        RouterAction::JobFailed { msg, .. } if msg.req_id == ReqId(3) && msg.error.http_status() == 503
    )));
    assert_eq!(
        router_c
            .cluster()
            .replica(p_rep_c)
            .unwrap()
            .load
            .active_seqs,
        0
    );
    assert_eq!(
        router_c.cache().pool_available_min(p_pool_c).unwrap(),
        p_avail_busy3
    );
    router_c.on_prefill_handoff_sent(PrefillHandoffSentMsg {
        manifest: [0; 32],
        req_id: ReqId(3),
        prefill_lease: p_lease3,
        decode_lease: d_lease3,
        sealed: Vec::new(),
        sealed_pages: 0,
        ok: false,
        error: Some("decode node down".into()),
        relay_commit: None,
    });
    assert_eq!(router_c.cache().pool_available_min(p_pool_c).unwrap(), 16);
    assert_eq!(router_c.active_count(), 0);
}

#[test]
fn prefilling_bound_handoff_sent_seals_prompt_pages_onto_decode_lease_and_prevents_tree_pollution()
{
    use keel_router::wire::SealPagesMsg;

    let caps = test_caps("test-model", 4);
    let domain = CacheDomain::from_capabilities(&caps);
    let mut router = Router::new(
        default_policy(),
        RouterConfig {
            min_gather_tokens: 0,
            ..RouterConfig::default()
        },
    );
    let p_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p-seal".into(),
                control_ep: "node-p".into(),
                link_addr: None,
                transport_peer_addr: "203.0.113.81:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![32, 8],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let d_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "d-seal".into(),
                control_ep: "node-d".into(),
                link_addr: None,
                transport_peer_addr: "203.0.113.82:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("fast")),
                        ep_name: "d0".into(),
                        capabilities: caps,
                        slots_per_kind: vec![32, 8],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let d_ws_regions = d_reg.replicas[0]
        .workspace()
        .unwrap()
        .workspace_regions
        .clone();

    // Warm up page 1001 so req 1 enters PrefillingBound with decode_matched_pages == 1 (M = 1 < N = 3).
    assert!(
        router
            .submit_job(make_job(10, "fast", vec![1; 4], vec![1001]))
            .accepted
    );
    let warm_actions = dispatch_with_worker_lead(&mut router);
    let warm_p = match &warm_actions[0] {
        RouterAction::RunPrefill { cmd, .. } => cmd.lease,
        other => panic!("unexpected {other:?}"),
    };
    let warm_d = match &warm_actions[1] {
        RouterAction::PrepareDecode { cmd, .. } => cmd.lease,
        other => panic!("unexpected {other:?}"),
    };
    router.on_seal_pages(SealPagesMsg {
        lease: warm_p,
        pages: vec![(PageKey(1001), Vec::new())],
    });
    router.on_prefill_handoff_sent(PrefillHandoffSentMsg {
        manifest: [0; 32],
        req_id: ReqId(10),
        prefill_lease: warm_p,
        decode_lease: warm_d,
        sealed: Vec::new(),
        sealed_pages: 1,
        ok: true,
        error: None,
        relay_commit: None,
    });
    router.on_finish_lease(FinishLeaseMsg {
        output_keys: Vec::new(),
        outputs: 0,
        req_id: ReqId(10),
        lease: warm_d,
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    assert_eq!(
        router
            .cache()
            .query_prefix(&domain, &[PageKey(1001)], &[], Some(&d_ws_regions))
            .local_pages,
        1
    );

    // Submit req 11 with 3 full pages [1001, 1002, 1003]: M = 1 matched, N = 3 total prompt pages.
    assert!(
        router
            .submit_job(make_job(11, "fast", vec![2; 12], vec![1001, 1002, 1003]))
            .accepted
    );
    let actions = dispatch_with_worker_lead(&mut router);
    let p_lease = match &actions[0] {
        RouterAction::RunPrefill { cmd, .. } => cmd.lease,
        other => panic!("unexpected {other:?}"),
    };
    let (d_lease, d_matched, d_page_tables) = match &actions[1] {
        RouterAction::PrepareDecode { cmd, .. } => {
            (cmd.lease, cmd.matched_pages, cmd.page_tables.clone())
        }
        other => panic!("unexpected {other:?}"),
    };
    assert_eq!(d_matched, 1);

    // P seals newly computed prompt pages [1002, 1003] and finishes P-Push.
    router.on_seal_pages(SealPagesMsg {
        lease: p_lease,
        pages: vec![(PageKey(1002), Vec::new()), (PageKey(1003), Vec::new())],
    });
    router.on_prefill_handoff_sent(PrefillHandoffSentMsg {
        manifest: [0; 32],
        req_id: ReqId(11),
        prefill_lease: p_lease,
        decode_lease: d_lease,
        sealed: Vec::new(),
        sealed_pages: 3,
        ok: true,
        error: None,
        relay_commit: None,
    });

    // All 3 prompt pages must now be globally visible replicas inside D's own workspace.
    let hit_after_handoff = router.cache().query_prefix(
        &domain,
        &[PageKey(1001), PageKey(1002), PageKey(1003)],
        &[],
        Some(&d_ws_regions),
    );
    assert_eq!(hit_after_handoff.usable_pages, 3);
    assert_eq!(hit_after_handoff.local_pages, 3);

    // D now generates a 4th full page (1004) and seals it on decode_lease: it must attach at
    // depth 4 under page 1003 using D's page-index-3 slot, never under page 1001!
    router.on_seal_pages(SealPagesMsg {
        lease: d_lease,
        pages: vec![(PageKey(1004), Vec::new())],
    });
    let hit_with_gen = router.cache().query_prefix(
        &domain,
        &[PageKey(1001), PageKey(1002), PageKey(1003), PageKey(1004)],
        &[],
        Some(&d_ws_regions),
    );
    assert_eq!(hit_with_gen.usable_pages, 4);
    assert_eq!(hit_with_gen.local_pages, 4);

    // Releasing decode_lease must keep [1001, 1002, 1003, 1004] parked on D for other requests,
    // even if P goes down afterwards.
    router.on_finish_lease(FinishLeaseMsg {
        output_keys: Vec::new(),
        outputs: 0,
        req_id: ReqId(11),
        lease: d_lease,
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    });

    // Verify no prefix tree pollution: attempting to seal page 1004 directly under page 1001
    // (at depth 1) must fail with ChainMismatch because 1004's parent is 1003, not 1001!
    let mut probe_router_job = make_job(12, "fast", vec![3; 8], vec![1001, 9999]);
    probe_router_job.max_new_tokens = 4;
    assert!(router.submit_job(probe_router_job).accepted);
    router.step();
    let probe_actions = router.take_actions();
    let probe_p_lease = match &probe_actions[0] {
        RouterAction::RunPrefill { cmd, .. } => {
            assert_eq!(cmd.matched_pages, 1);
            cmd.lease
        }
        other => panic!("unexpected {other:?}"),
    };
    let seal_under_1001 = router.cache_mut().seal(probe_p_lease, PageKey(1004), &[]);
    assert!(
        seal_under_1001.is_err(),
        "page 1004 must be chained under 1003 (depth 4), not 1001 (depth 2)"
    );
    router.cancel_job(ReqId(12));
    let _ = router.take_actions();

    // Verify a follow-up request on D reuses all 4 pages locally at exact physical slots [0..4].
    router.on_node_down(p_reg.node_id);
    let _ = router.take_actions();
    let surviving = router.cache().query_prefix(
        &domain,
        &[PageKey(1001), PageKey(1002), PageKey(1003), PageKey(1004)],
        &[],
        Some(&d_ws_regions),
    );
    assert_eq!(surviving.usable_pages, 4);
    assert_eq!(surviving.local_pages, 4);
    // Confirm the 4th page slot sealed onto D was D's page-table slot index 3 (not index 1).
    let d_slot_3 = d_page_tables[0].1[3];
    let d_slot_1 = d_page_tables[0].1[1];
    assert_ne!(d_slot_3, d_slot_1);
}

#[test]
fn prefilling_bound_decode_error_finish_lease_keeps_decode_lease_fenced_until_prefill_exits() {
    let caps = test_caps("test-model", 4);
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let p_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p-derr".into(),
                control_ep: "node-p".into(),
                link_addr: None,
                transport_peer_addr: "203.0.113.97:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let d_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "d-derr".into(),
                control_ep: "node-d".into(),
                link_addr: None,
                transport_peer_addr: "203.0.113.98:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("fast")),
                        ep_name: "d0".into(),
                        capabilities: caps,
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let p_pool = p_reg.replicas[0].workspace().unwrap().workspace_pool;
    let d_pool = d_reg.replicas[0].workspace().unwrap().workspace_pool;
    let p_rep = p_reg.replicas[0].replica_id;
    let d_rep = d_reg.replicas[0].replica_id;

    assert!(
        router
            .submit_job(make_job(1, "fast", vec![1; 8], vec![501, 502]))
            .accepted
    );
    let actions = dispatch_with_worker_lead(&mut router);
    let p_lease = match &actions[0] {
        RouterAction::RunPrefill { cmd, .. } => cmd.lease,
        other => panic!("unexpected {other:?}"),
    };
    let d_lease = match &actions[1] {
        RouterAction::PrepareDecode { cmd, .. } => cmd.lease,
        other => panic!("unexpected {other:?}"),
    };
    let p_avail_busy = router.cache().pool_available_min(p_pool).unwrap();
    let d_avail_busy = router.cache().pool_available_min(d_pool).unwrap();
    assert!(p_avail_busy < 16 && d_avail_busy < 16);

    // D fails PrepareDecode / DecodePrefix and sends FINISH_LEASE(decode_lease, Some(err)).
    router.on_finish_lease(FinishLeaseMsg {
        output_keys: Vec::new(),
        outputs: 0,
        req_id: ReqId(1),
        lease: d_lease,
        error: Some("prepared decode prefix transfer failed".into()),
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    let err_actions = router.take_actions();
    assert!(
        err_actions.iter().any(|a| matches!(
            a,
            RouterAction::CancelOnNode { node_id, msg }
                if *node_id == p_reg.node_id && msg.req_id == ReqId(1) && msg.replica_id == Some(p_rep)
        )),
        "expected CancelOnNode for P replica, got {err_actions:?}"
    );
    let failed_count = err_actions
        .iter()
        .filter(|a| matches!(a, RouterAction::JobFailed { msg, .. } if msg.req_id == ReqId(1)))
        .count();
    assert_eq!(failed_count, 1, "expected exactly one JobFailed");
    assert_eq!(router.cluster().replica(p_rep).unwrap().load.active_seqs, 0);
    assert_eq!(router.cluster().replica(d_rep).unwrap().reserved_seqs, 0);
    assert_eq!(
        router.cluster().replica(d_rep).unwrap().reserved_kv_tokens,
        0
    );
    // decode_lease MUST remain fenced until P confirms DMA stop.
    assert_eq!(
        router.cache().pool_available_min(d_pool).unwrap(),
        d_avail_busy,
        "decode_lease must not be released while P DMA may still write D slots"
    );
    assert_eq!(
        router.cache().pool_available_min(p_pool).unwrap(),
        p_avail_busy
    );
    assert_eq!(router.active_count(), 1);

    // Once P confirms DMA fence via PREFILL_HANDOFF_SENT { ok: false }, both leases release and
    // no duplicate JobFailed is emitted.
    router.on_prefill_handoff_sent(PrefillHandoffSentMsg {
        manifest: [0; 32],
        req_id: ReqId(1),
        prefill_lease: p_lease,
        decode_lease: d_lease,
        sealed: Vec::new(),
        sealed_pages: 0,
        ok: false,
        error: Some("cancelled".into()),
        relay_commit: None,
    });
    assert!(
        router.take_actions().is_empty(),
        "must not emit a second JobFailed when P finishes cancelling"
    );
    assert_eq!(router.cache().pool_available_min(p_pool).unwrap(), 16);
    assert_eq!(router.cache().pool_available_min(d_pool).unwrap(), 16);
    assert_eq!(router.active_count(), 0);
}

#[test]
fn dual_lease_cancelling_p_done_or_p_down_does_not_release_live_decode_lease() {
    let caps = test_caps("test-model", 4);

    // Case A: P confirms PREFILL_HANDOFF_SENT first while D is still running.
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let p_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p-dual-a".into(),
                control_ep: "node-p".into(),
                link_addr: None,
                transport_peer_addr: "203.0.113.113:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let d_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "d-dual-a".into(),
                control_ep: "node-d".into(),
                link_addr: None,
                transport_peer_addr: "203.0.113.114:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("fast")),
                        ep_name: "d0".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let p_pool = p_reg.replicas[0].workspace().unwrap().workspace_pool;
    let d_pool = d_reg.replicas[0].workspace().unwrap().workspace_pool;

    assert!(
        router
            .submit_job(make_job(1, "fast", vec![1; 6], vec![601]))
            .accepted
    );
    let actions = dispatch_with_worker_lead(&mut router);
    let p_lease = match &actions[0] {
        RouterAction::RunPrefill { cmd, .. } => cmd.lease,
        other => panic!("unexpected {other:?}"),
    };
    let d_lease = match &actions[1] {
        RouterAction::PrepareDecode { cmd, .. } => cmd.lease,
        other => panic!("unexpected {other:?}"),
    };
    let d_avail_busy = router.cache().pool_available_min(d_pool).unwrap();

    router.cancel_job(ReqId(1));
    let _ = router.take_actions();

    // P reports back first: p_lease frees, but live D's decode_lease MUST stay held!
    router.on_prefill_handoff_sent(PrefillHandoffSentMsg {
        manifest: [0; 32],
        req_id: ReqId(1),
        prefill_lease: p_lease,
        decode_lease: d_lease,
        sealed: Vec::new(),
        sealed_pages: 0,
        ok: false,
        error: Some("cancelled".into()),
        relay_commit: None,
    });
    assert_eq!(router.cache().pool_available_min(p_pool).unwrap(), 16);
    assert_eq!(
        router.cache().pool_available_min(d_pool).unwrap(),
        d_avail_busy,
        "decode_lease must stay pinned until live D confirms FINISH_LEASE"
    );
    assert_eq!(router.active_count(), 1);

    // D now confirms FINISH_LEASE -> decode_lease frees cleanly.
    router.on_finish_lease(FinishLeaseMsg {
        output_keys: Vec::new(),
        outputs: 0,
        req_id: ReqId(1),
        lease: d_lease,
        error: Some("cancelled".into()),
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    assert_eq!(router.cache().pool_available_min(d_pool).unwrap(), 16);
    assert_eq!(router.active_count(), 0);

    // Case B: P node goes down during dual-lease Cancelling while D is still running.
    assert!(
        router
            .submit_job(make_job(2, "fast", vec![2; 6], vec![602]))
            .accepted
    );
    let actions2 = dispatch_with_worker_lead(&mut router);
    let d_lease2 = match &actions2[1] {
        RouterAction::PrepareDecode { cmd, .. } => cmd.lease,
        other => panic!("unexpected {other:?}"),
    };
    let d_avail_busy2 = router.cache().pool_available_min(d_pool).unwrap();

    router.cancel_job(ReqId(2));
    let _ = router.take_actions();

    router.on_node_down(p_reg.node_id);
    assert_eq!(
        router.cache().pool_available_min(d_pool).unwrap(),
        d_avail_busy2,
        "P node down must not release a live D's decode_lease"
    );
    assert_eq!(router.active_count(), 1);

    router.on_finish_lease(FinishLeaseMsg {
        output_keys: Vec::new(),
        outputs: 0,
        req_id: ReqId(2),
        lease: d_lease2,
        error: Some("cancelled".into()),
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    assert_eq!(
        router.cache().pool_available_min(d_pool).unwrap(),
        d_avail_busy2
    );
    assert!(router.confirm_io_stopped(router.fence_target(p_reg.node_id).unwrap()));
    assert_eq!(router.cache().pool_available_min(d_pool).unwrap(), 16);
    assert_eq!(router.active_count(), 0);
}

#[test]
fn min_gather_tokens_preserves_boundary_snapshot_prefix() {
    use keel_router::policy::{PrefillDispatch, PrefillPolicy, PrefillSchedView};
    use keel_router::{
        BoundaryGrant, CompositePolicy, PrefillRequestDirective,
        policy::defaults::{
            BaselineDecodePolicy, LeadStepHandoffPolicy, LeastLoadedPreprocess, LocalityCachePolicy,
        },
    };

    struct BoundaryPrefillPolicy;
    impl PrefillPolicy for BoundaryPrefillPolicy {
        fn schedule_prefill(&mut self, view: &PrefillSchedView<'_>) -> Vec<PrefillDispatch> {
            let Some(rep) = view.replicas.first() else {
                return Vec::new();
            };
            view.queued
                .iter()
                .map(|q| PrefillDispatch {
                    req_id: q.req_id,
                    replica_id: rep.id,
                    max_use_pages: u32::MAX,
                    need_boundary: vec![KindId(1)],
                    snapshots: Some(BoundaryGrant {
                        every: 100,
                        last: true,
                        max_full: 100,
                    }),
                    extra_pages: 0,
                    directive: PrefillRequestDirective::default(),
                })
                .collect()
        }
    }

    let caps = Capabilities {
        scheduling: Default::default(),
        replay: None,
        protocol_version: PROTOCOL_VERSION,
        engine_name: "vllm-slave".into(),
        build_id: "test".into(),
        model_id: "boundary-model".into(),
        cache_compat: format!("{:032x}", 0xb0u128),
        page_tokens: 64,
        vocab_size: 32000,
        max_seqs: 4,
        max_batch_tokens: 4096,
        max_queue_depth: 4,
        modes: vec![ExecMode::Prefill, ExecMode::Decode],
        features: Vec::new(),
        kv_kinds: vec![
            KvKindSpec {
                schema: Default::default(),
                id: KindId(0),
                name: "kv".into(),
                coverage: Coverage::EveryPage,
                ranks: vec![KvRankSpec {
                    rank: 0,
                    gpu_uuid: None,
                    gpu_ordinal: Some(0),
                    numa: Some(0),
                    slot_bytes: 1024,
                    parts: vec![PartSpec {
                        offset: 0,
                        len: 1024,
                    }],
                    layout: KvLayout::SlotMajor,
                    part_ids: vec![],
                    dtype: "u8".into(),
                    packing: "plain".into(),
                }],
            },
            KvKindSpec {
                schema: Default::default(),
                id: KindId(1),
                name: "swa_boundary".into(),
                coverage: Coverage::Boundary,
                ranks: vec![KvRankSpec {
                    rank: 0,
                    gpu_uuid: None,
                    gpu_ordinal: Some(0),
                    numa: Some(0),
                    slot_bytes: 256,
                    parts: vec![PartSpec {
                        offset: 0,
                        len: 256,
                    }],
                    layout: KvLayout::SlotMajor,
                    part_ids: vec![],
                    dtype: "u8".into(),
                    packing: "plain".into(),
                }],
            },
        ],
        buckets: Vec::new(),
        extensions: serde_json::Value::Null,
    };
    let domain = CacheDomain::from_capabilities(&caps);

    let policy = CompositePolicy {
        preprocess: LeastLoadedPreprocess::default(),
        prefill: BoundaryPrefillPolicy,
        decode: BaselineDecodePolicy::default(),
        cache: LocalityCachePolicy::default(),
        handoff_lead: LeadStepHandoffPolicy::post_prefill(),
    };
    let mut router = Router::new(
        policy,
        RouterConfig {
            min_gather_tokens: 512,
            ..RouterConfig::default()
        },
    );
    let reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p-boundary".into(),
                control_ep: "node-p".into(),
                link_addr: None,
                transport_peer_addr: "203.0.113.129:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: vec![HostPoolRegistration {
                    tier: CacheTier::HostLocal,
                    domain: domain.clone(),
                    slots_per_kind: vec![(KindId(0), 64), (KindId(1), 16)],
                    exports: Vec::new(),
                    handoff_staging_slots: 0,
                    staging_exports: Vec::new(),
                    scope: keel_router::StorageScope::Local,
                }],
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps,
                        slots_per_kind: vec![32, 16],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let gpu_pool = reg.replicas[0].workspace().unwrap().workspace_pool;
    let keys: Vec<PageKey> = (1..=10).map(PageKey).collect();

    // Seed a 10-page prefix whose ONLY Boundary snapshot is at page 10 (index 9).
    let mut seed_job = make_job(1, "boundary-model", vec![1; 640], (1..=10).collect());
    seed_job.model_id = "boundary-model".into();
    seed_job.tier = TierId::new("fast");
    assert!(router.submit_job(seed_job).accepted);
    router.step();
    let seed_cmd = match router.take_actions().pop().unwrap() {
        RouterAction::RunPrefill { cmd, .. } => cmd,
        other => panic!("unexpected {other:?}"),
    };
    let bslot = seed_cmd
        .private_slots
        .iter()
        .find(|(k, _)| *k == KindId(1))
        .expect("boundary snapshot slot")
        .1;
    let mut sealed = Vec::new();
    for (i, &k) in keys.iter().enumerate() {
        let extra = if i == 9 { vec![bslot] } else { Vec::new() };
        sealed.push((k, extra));
    }
    router.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: ReqId(1),
            prefill_node: reg.node_id,
            prefill_replica: reg.replicas[0].replica_id,
            prefill_lease: seed_cmd.lease,
            first_token: 1,
            first_token_logprob: None,
            sealed_pages: 10,
            tail_pages: Vec::new(),
            state_slots: Vec::new(),
            prompt_usage: PromptUsage::default(),
        },
        sealed,
        error: None,
    });
    router.cancel_job(ReqId(1));
    let _ = router.take_actions();

    // Split the radix tree at page 8 by also sealing a sibling branch [1..=8, 99] (kept hotter
    // by touching/sealing second) so [1..=8] is an internal parent node in GPU L1 while leaf
    // [9, 10] can be evicted independently to HostLocal!
    let mut split_job = make_job(10, "fast", vec![1; 576], vec![1, 2, 3, 4, 5, 6, 7, 8, 99]);
    split_job.model_id = "boundary-model".into();
    assert!(router.submit_job(split_job).accepted);
    router.step();
    let split_cmd = match router.take_actions().pop().unwrap() {
        RouterAction::RunPrefill { cmd, .. } => cmd,
        other => panic!("unexpected {other:?}"),
    };
    router.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: ReqId(10),
            prefill_node: reg.node_id,
            prefill_replica: reg.replicas[0].replica_id,
            prefill_lease: split_cmd.lease,
            first_token: 1,
            first_token_logprob: None,
            sealed_pages: 9,
            tail_pages: Vec::new(),
            state_slots: Vec::new(),
            prompt_usage: PromptUsage::default(),
        },
        sealed: vec![
            (PageKey(1), Vec::new()),
            (PageKey(2), Vec::new()),
            (PageKey(3), Vec::new()),
            (PageKey(4), Vec::new()),
            (PageKey(5), Vec::new()),
            (PageKey(6), Vec::new()),
            (PageKey(7), Vec::new()),
            (PageKey(8), Vec::new()),
            (PageKey(99), Vec::new()),
        ],
        error: None,
    });
    router.cancel_job(ReqId(10));
    let _ = router.take_actions();

    // Evict just leaf [9, 10] (2 pages) from GPU L1 -> HostLocal while keeping internal parent
    // [1..=8] resident in GPU L1, so local_l1 == 8, usable == 10, and
    // query_prefix(keys[..8], [Boundary]).usable_pages == 0.
    let avail_before = router.cache().pool_available_min(gpu_pool).unwrap();
    let rec = router.drive_reclaim_chain(
        ReclaimPlan {
            pool: gpu_pool,
            kind: KindId(0),
            target_free: avail_before + 2,
            max_nodes: 8,
        },
        0,
    );
    for batch in rec.batches {
        router.on_reclaim_done(ReclaimDoneMsg {
            ticket: batch.ticket,
            ok: true,
        });
    }
    let _ = router.take_actions();
    let (usable, local_l1) =
        router
            .cache()
            .prefix_local_contiguous(&domain, gpu_pool, &keys, u32::MAX, &[KindId(1)]);
    assert_eq!(usable, 10);
    assert_eq!(local_l1, 8);
    assert_eq!(
        router
            .cache()
            .query_prefix(&domain, &keys[..8], &[KindId(1)], None)
            .usable_pages,
        0
    );

    // Now submit req 2 with the same 10-page prefix: even though (usable - local_l1)*64 = 128 < 512,
    // truncating to local_l1 = 8 would drop usable_pages from 10 to 0 (gain = 640 >= 512), so
    // Router must NOT truncate and must match all 10 pages!
    let mut job2 = make_job(2, "fast", vec![1; 640], (1..=10).collect());
    job2.model_id = "boundary-model".into();
    assert!(router.submit_job(job2).accepted);
    router.step();
    let cmd2 = match router.take_actions().pop().unwrap() {
        RouterAction::RunPrefill { cmd, .. } => cmd,
        other => panic!("unexpected {other:?}"),
    };
    assert_eq!(
        cmd2.matched_pages, 10,
        "min_gather_tokens must not truncate across a Boundary gap to 0 usable pages"
    );
}

#[test]
fn chunk_peer_down_cleans_directory_budget_and_broadcasts_removed_peers() {
    use keel_link::{DialSpec, LinkAddr, Retry};
    use keel_router::wire::{
        CHUNK_NOTIFY, CHUNK_REGISTER, CHUNK_SYNC, ChunkMutation, ChunkPeerWire, ChunkRegisterReq,
        ChunkSyncRequest, Inventory,
    };

    let router_link = Link::new(LinkConfig {
        name: "chunk-down-router".into(),
        listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
        ..LinkConfig::default()
    })
    .unwrap();
    let router_listen = router_link.local_addr().expect("router local_addr");
    let router_ep = router_link
        .endpoint("router", EndpointOpts::default())
        .unwrap();
    let router_addr = router_ep.addr();
    let mut router = RouterEndpoint::new(
        Router::new(default_policy(), RouterConfig::default()),
        router_link.clone(),
        router_ep,
    );
    let mut w1 = router_link
        .endpoint("pp-survivor", EndpointOpts::default())
        .unwrap();

    let registration = |name: &str, ep: &str, capacity_bytes| ChunkRegisterReq {
        arena_epoch: 1,
        peer: ChunkPeerWire {
            proc_name: name.into(),
            ep_name: ep.into(),
            link_addr: None,
            fabric_addr: format!("loopback:{name}"),
            arena_desc: vec![1],
            capacity_bytes,
            free_bytes: capacity_bytes,
        },
    };
    w1.call(
        router_addr,
        &CHUNK_REGISTER,
        registration("w1", "pp-survivor", 2000),
        CallOpts::default(),
    )
    .unwrap();

    // Connect a remote worker w2 over TCP so dropping it triggers a real PeerEvent::Down.
    let w2_link = Link::new(LinkConfig {
        name: "w2-proc".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let w2_peer = w2_link
        .dial(DialSpec {
            name: "chunk-down-router".into(),
            addr: router_listen,
            retry: Retry::Backoff {
                initial: Duration::from_millis(10),
                max: Duration::from_millis(50),
                attempts: None,
            },
        })
        .unwrap();
    let mut w2_ep = w2_link
        .endpoint("pp-remote", EndpointOpts::default())
        .unwrap();

    let connect_dl = std::time::Instant::now() + Duration::from_secs(5);
    while w2_link.session(w2_peer).is_none() {
        router_link.poll();
        w2_link.poll();
        router.poll();
        assert!(
            std::time::Instant::now() < connect_dl,
            "w2 failed to connect"
        );
        std::thread::sleep(Duration::from_millis(2));
    }

    let w2_key = [0xABu8; 16];
    let remote_router_addr = keel_link::Addr {
        peer: w2_peer,
        ep: keel_link::EpId::of("router"),
    };
    w2_ep
        .call(
            remote_router_addr,
            &CHUNK_REGISTER,
            registration("w2-proc", "pp-remote", 4000),
            CallOpts::default(),
        )
        .unwrap();
    let identity = loop {
        router_link.poll();
        w2_link.poll();
        router.poll();
        if let Some(Incoming::Reply { result, .. }) = w2_ep.poll() {
            break result.unwrap().take(&CHUNK_REGISTER).unwrap().identity;
        }
        assert!(std::time::Instant::now() < connect_dl);
    };
    w2_ep
        .call(
            remote_router_addr,
            &CHUNK_SYNC,
            ChunkSyncRequest {
                identity,
                report_seq: 1,
                drain_epoch: 1,
                inventory: Inventory::Complete,
                mutations: vec![ChunkMutation::Publish {
                    key: w2_key,
                    generation: 1,
                    offset: 0,
                    len: 500,
                    expected: None,
                    source_drain_epoch: 0,
                }],
                ..Default::default()
            },
            CallOpts::default(),
        )
        .unwrap();

    let reg_dl = std::time::Instant::now() + Duration::from_secs(5);
    while router.chunk_directory().budget_bytes() != 6000 || router.chunk_directory().len() != 1 {
        router_link.poll();
        w2_link.poll();
        router.poll();
        while w1.poll().is_some() {}
        assert!(
            std::time::Instant::now() < reg_dl,
            "timed out registering w2"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
    // Drain any pre-disconnect deltas on w1.
    for _ in 0..10 {
        router_link.poll();
        w2_link.poll();
        router.poll();
        while w1.poll().is_some() {}
        std::thread::sleep(Duration::from_millis(1));
    }

    // Drop w2_ep + w2_link to close the TCP peer and fire PeerEvent::Down on router.
    drop(w2_ep);
    drop(w2_link);

    let down_dl = std::time::Instant::now() + Duration::from_secs(5);
    let mut notified = false;
    while !notified || !router.chunk_directory().is_empty() {
        router_link.poll();
        router.poll();
        while let Some(ev) = w1.poll() {
            if let Incoming::Message(env) = ev
                && env.method() == CHUNK_NOTIFY.id()
            {
                notified = true;
            }
        }
        assert!(
            std::time::Instant::now() < down_dl,
            "timed out on peer loss"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(router.chunk_directory().location(&w2_key), None);
    assert_eq!(router.chunk_directory().budget_bytes(), 2000);
    assert_eq!(router.chunk_directory().len(), 0);
}

#[test]
fn locality_cache_policy_prefers_same_node_host_local_and_decode_policy_weights_local_prefix() {
    use keel_router::policy::{
        CachePolicy, DecodeDecision, DecodeJobView, DecodePolicy, DecodeTierView,
    };
    use keel_router::{HandoffLocation, ReplicaState, SlotLocation};

    // 1. LocalityCachePolicy: same-node HostLocal beats remote GpuWorkspace.
    let cache_policy = default_policy().cache;
    let local_host = SlotLocation {
        slot: SlotRef {
            span: None,
            region: RegionId(10),
            index: 0,
        },
        node: NodeId(1),
        tier: CacheTier::HostLocal,
        same_node_as_dst: true,
    };
    let remote_gpu = SlotLocation {
        slot: SlotRef {
            span: None,
            region: RegionId(11),
            index: 0,
        },
        node: NodeId(2),
        tier: CacheTier::GpuWorkspace,
        same_node_as_dst: false,
    };
    let local_pool = SlotLocation {
        slot: SlotRef {
            span: None,
            region: RegionId(12),
            index: 0,
        },
        node: NodeId(1),
        tier: CacheTier::HostPool,
        same_node_as_dst: true,
    };
    let remote_host = SlotLocation {
        slot: SlotRef {
            span: None,
            region: RegionId(13),
            index: 0,
        },
        node: NodeId(2),
        tier: CacheTier::HostLocal,
        same_node_as_dst: false,
    };
    let local_storage_p1 = SlotLocation {
        slot: SlotRef {
            span: None,
            region: RegionId(14),
            index: 0,
        },
        node: NodeId(1),
        tier: CacheTier::Storage { priority: 1 },
        same_node_as_dst: true,
    };
    let remote_storage_p0 = SlotLocation {
        slot: SlotRef {
            span: None,
            region: RegionId(15),
            index: 0,
        },
        node: NodeId(2),
        tier: CacheTier::Storage { priority: 0 },
        same_node_as_dst: false,
    };
    assert_eq!(
        cache_policy
            .select_load_source(NodeId(1), &[remote_gpu, local_host])
            .unwrap()
            .region,
        RegionId(10),
        "same-node HostLocal must beat remote GpuWorkspace"
    );
    assert_eq!(
        cache_policy
            .select_load_source(NodeId(1), &[local_pool, remote_gpu])
            .unwrap()
            .region,
        RegionId(11),
        "remote GpuWorkspace must beat same-node HostPool"
    );
    assert_eq!(
        cache_policy
            .select_load_source(NodeId(1), &[remote_host, local_pool])
            .unwrap()
            .region,
        RegionId(12),
        "same-node HostPool must beat remote HostLocal"
    );
    assert_eq!(
        cache_policy
            .select_load_source(NodeId(1), &[remote_storage_p0, local_storage_p1])
            .unwrap()
            .region,
        RegionId(14),
        "same-node Storage must beat remote Storage"
    );

    // 2. BaselineDecodePolicy: large local prefix hit outweighs tiny token load difference.
    let mut caps = test_caps("test-model", 8);
    caps.page_tokens = 64;
    let domain = CacheDomain::from_capabilities(&caps);
    let make_rep = |id: u32, node_id: u32, active_kv_tokens: u64| ReplicaState {
        parallelism: Default::default(),
        registration: None,
        device: None,
        role_generation: 0,
        pending_role: None,
        id: ReplicaId(id),
        node_id: NodeId(node_id),
        proc_name: format!("d-{id}"),
        ep_name: format!("d{id}"),
        role: ReplicaRole::Decode,
        tier: Some(TierId::new("fast")),
        domain: domain.clone(),
        capabilities: caps.clone(),
        workspace_pool: PoolId(id),
        workspace_regions: vec![RegionId(id)],
        load: ReplicaLoadReport {
            replica_id: ReplicaId(id),
            active_seqs: 1,
            queued_tokens: 0,
            active_kv_tokens,
            free_kv_slots: 128,
            tpot_us: 1000,
            healthy: true,
            draining: false,
            sched: Default::default(),
            ..Default::default()
        },
        reserved_seqs: 0,
        reserved_kv_tokens: 0,
        prefill_work: Default::default(),
        free_handoff_slots: u32::MAX,
        healthy: true,
        draining: false,
        admin_draining: false,
        replica_epoch: 0,
        health_state: Default::default(),
    };
    let d_cached = make_rep(1, 2, 100);
    let d_slightly_lighter = make_rep(2, 1, 99);
    let tier = TierId::new("fast");
    let job = DecodeJobView {
        req_id: ReqId(77),
        model_id: "test-model",
        tier: &tier,
        priority: 0,
        prompt_tokens: 10_240,
        max_new_tokens: 128,
        prefill_replica: None,
        prefill_node: NodeId(1),
        location: HandoffLocation::OnPrefillGpu,
        wait_time: Duration::ZERO,
        policy_meta: &[],
    };
    let mut decode_policy = default_policy().decode;
    let decision = decode_policy.schedule_decode(
        &job,
        &DecodeTierView {
            tier: &tier,
            replicas: &[&d_slightly_lighter, &d_cached],
            replica_local_prefix_pages: &[(ReplicaId(1), 160), (ReplicaId(2), 0)],
        },
    );
    assert_eq!(
        decision,
        DecodeDecision::Dispatch {
            replica_id: ReplicaId(1),
            decode_pages: decode_policy.default_decode_pages,
        },
        "10240-token local prefix hit must beat a 1-token load difference"
    );
}

#[test]
fn policy_slices_advance_prefill_and_finish_one_idle_decode_sweep() {
    let link = Link::new(LinkConfig {
        name: "slices".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let mut node = link.endpoint("node", EndpointOpts::default()).unwrap();
    let mut router = Router::new(post_prefill_policy(), RouterConfig::default());
    let registration = router
        .register_node(
            RegisterNodeReq {
                proc_name: link.name().into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: String::new(),
                host_mem_bytes: 0,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: test_caps("test-model", 4),
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            Some(node.addr()),
        )
        .unwrap();
    for id in 1..=3 {
        assert!(
            router
                .submit_job(make_job(id, "fast", vec![1; 4], vec![id.into()]))
                .accepted
        );
    }
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let mut endpoint = RouterEndpoint::new(router, link, router_ep);
    let budget = keel_router::RouterBudget {
        decode_candidates: 1,
        prefill_admissions: 1,
        ..Default::default()
    };
    let mut commands = Vec::new();
    for id in 1..=3 {
        assert_eq!(endpoint.poll_budgeted(budget).more, id < 3);
        let Some(Incoming::Message(envelope)) = node.poll() else {
            panic!("missing dispatch");
        };
        let cmd = envelope.take(&RUN_PREFILL).unwrap();
        assert_eq!(cmd.job.req_id, ReqId(id));
        commands.push(cmd);
        assert!(node.poll().is_none());
    }
    for cmd in commands {
        endpoint.router_mut().on_prefill_done(PrefillDoneMsg {
            handoff: HandoffDesc {
                req_id: cmd.job.req_id,
                prefill_node: registration.node_id,
                prefill_replica: cmd.replica_id,
                prefill_lease: cmd.lease,
                first_token: 42,
                first_token_logprob: None,
                sealed_pages: 1,
                tail_pages: Vec::new(),
                state_slots: Vec::new(),
                prompt_usage: PromptUsage::default(),
            },
            sealed: vec![(cmd.job.page_keys[0], Vec::new())],
            error: None,
        });
    }
    assert_eq!(endpoint.router().decode_queue_len(), 3);
    for round in 1..=3 {
        assert_eq!(endpoint.poll_budgeted(budget).more, round < 3);
    }
    assert_eq!(endpoint.router().decode_queue_len(), 3);
}

#[test]
fn replacing_and_cancelling_soft_pins_retire_old_expiration_entries() {
    use keel_router::{PinId, PrefillQueue, PrefixQueryResult};
    use std::time::Instant;

    let mut queue = PrefillQueue::new(3, 1 << 20);
    let now = Instant::now();
    let ttl = Duration::from_millis(5);
    for id in 1..=3 {
        queue
            .push(
                make_job(id, "fast", vec![1; 4], vec![1]),
                PrefixQueryResult::default(),
            )
            .unwrap();
        queue.set_pin(ReqId(id), PinId(id), 1, now);
    }
    queue.set_pin(ReqId(1), PinId(4), 2, now + ttl);
    queue.remove(ReqId(2));
    assert_eq!(queue.expired_pin_reqs(now + ttl, ttl), [ReqId(3)]);
    assert_eq!(queue.clear_pin(ReqId(3)), Some(PinId(3)));
    assert_eq!(queue.expired_pin_reqs(now + 2 * ttl, ttl), [ReqId(1)]);
    assert_eq!(queue.pinned_pages(), 2);
}

#[test]
fn vision_placement_reserves_no_kv_and_blocks_role_change_until_cancel() {
    use keel_router::wire::{AdminReplicaRoleReq, VisionResult};
    let mut router = Router::new(
        default_policy(),
        RouterConfig {
            reject_when_no_healthy_replicas: true,
            ..RouterConfig::default()
        },
    );
    let mut caps = test_caps("test-model", 4);
    caps.features.push("batch_aux".into());
    let reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "hybrid".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "loopback:hybrid".into(),
                host_mem_bytes: 0,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: vec![],
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Hybrid,
                        tier: Some(TierId::new("fast")),
                        ep_name: "h0".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![8, 1],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let rid = reg.replicas[0].replica_id;
    let mut job = make_job(92, "fast", vec![1; 8], vec![11, 12]);
    let mut wrong = CacheDomain::from_capabilities(&caps);
    wrong.cache_compat += 1;
    job.cache_domain = Some(wrong);
    assert!(router.submit_job(job.clone()).accepted);
    assert_eq!(router.prefill_queue_len(), 1);
    router.cancel_job(job.req_id);
    assert!(
        !router
            .submit_job(make_job(93, "fast", vec![1; 36], vec![1; 9]))
            .accepted
    );
    job.cache_domain = Some(CacheDomain::from_capabilities(&caps));
    job.media_spans.push(keel_router::MediaSpanInput {
        media_id: [7; 16],
        start_token: 0,
        end_token: 2,
    });
    job.media_blobs.push(MediaBlobRef {
        worker_proc: "pp".into(),
        worker_ep: "in".into(),
        worker_link_addr: None,
        blob_id: 42,
        media_id: [7; 16],
        compressed_bytes: 10,
        target_width: 2,
        target_height: 2,
        grid_h: 1,
        grid_w: 1,
    });
    let req_id = job.req_id;
    assert!(router.submit_job(job).accepted);
    router.step();
    let actions = router.take_actions();
    let [RouterAction::PrepareVision { cmd, .. }] = actions.as_slice() else {
        panic!("expected vision preparation")
    };
    assert!(router.vision_pending_for(rid));
    assert!(
        router
            .cache()
            .pool_occupancies()
            .iter()
            .all(|p| p.used == 0)
    );
    let change = AdminReplicaRoleReq {
        restart: false,
        replica_id: rid,
        expected_generation: 0,
        role: ReplicaRole::Prefill,
        tier: None,
    };
    assert!(router.request_role_change(change.clone()).is_err());
    router.cancel_job(req_id);
    router.on_vision_result(VisionResult {
        attempt: cmd.attempt,
        req_id,
        replica_id: rid,
        error: None,
    });
    router.step();
    assert!(!router.vision_pending_for(rid));
    assert_eq!(router.prefill_queue_len(), 0);
    assert!(
        router
            .take_actions()
            .iter()
            .all(|a| !matches!(a, RouterAction::RunPrefill { .. }))
    );
    assert!(router.request_role_change(change).is_ok());
}

#[test]
fn fifo_tombstones_do_not_resurrect_an_earlier_attempt() {
    use keel_router::{PrefillQueue, PrefixQueryResult};
    let mut queue = PrefillQueue::new(3, 1 << 20);
    for id in [1, 2, 3] {
        queue
            .push(
                make_job(id, "fast", vec![5; 4], vec![2]),
                PrefixQueryResult::default(),
            )
            .unwrap();
    }
    let e = queue.remove(ReqId(2)).unwrap();
    queue.push(e.job, e.prefix_hit).unwrap();
    let queued: Vec<_> = queue.iter_fifo().map(|e| e.job.req_id.0).collect();
    assert_eq!(queued, [1, 3, 2]);
}

#[test]
fn cached_media_requires_a_local_model_approved_prefix_and_preserves_stash_cleanup() {
    use keel_router::defaults::{
        BaselineDecodePolicy, BaselinePrefillPolicy, LeastLoadedPreprocess, LocalityCachePolicy,
    };
    use keel_router::{
        CompositePolicy, PrefillDispatch, PrefillPolicy, PrefillSchedView, ReplicaState,
    };
    struct Images {
        skip: bool,
    }
    impl PrefillPolicy for Images {
        fn schedule_prefill(&mut self, view: &PrefillSchedView<'_>) -> Vec<PrefillDispatch> {
            BaselinePrefillPolicy::default().schedule_prefill(view)
        }
        fn can_skip_vision(&self, _: &PreprocessedJob, _: &ReplicaState, _: u32) -> bool {
            self.skip
        }
    }
    let policy = CompositePolicy {
        prefill: Images { skip: true },
        decode: BaselineDecodePolicy::default(),
        cache: LocalityCachePolicy::default(),
        preprocess: LeastLoadedPreprocess::default(),
        handoff_lead: LeadStepHandoffPolicy::post_prefill(),
    };
    let mut router = Router::new(policy, RouterConfig::default());
    let mut caps = test_caps("test-model", 4);
    caps.replay = Some(keel_engine_protocol::ReplayRequirements::default());
    caps.features
        .push(keel_engine_protocol::VISION_BATCH_V1.into());
    router
        .register_node(
            RegisterNodeReq {
                proc_name: "images".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "loopback:images".into(),
                host_mem_bytes: 0,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: vec![],
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Hybrid,
                        tier: Some(TierId::new("fast")),
                        ep_name: "h0".into(),
                        capabilities: caps,
                        slots_per_kind: vec![24, 2],
                        exports: vec![],
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let text = make_job(1, "fast", vec![1; 12], vec![10, 20, 30]);
    assert!(router.submit_job(text.clone()).accepted);
    router.step();
    let RouterAction::RunPrefill { cmd, .. } = router.take_actions().pop().unwrap() else {
        panic!("seed prefill")
    };
    router.on_seal_pages(keel_router::wire::SealPagesMsg {
        lease: cmd.lease,
        pages: text.page_keys.iter().map(|&k| (k, Vec::new())).collect(),
    });
    router.on_finish_lease(FinishLeaseMsg {
        output_keys: Vec::new(),
        outputs: 0,
        req_id: ReqId(1),
        lease: cmd.lease,
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    assert!(router.take_actions().is_empty());
    for (id, end, skip, expect_bypass) in [
        (2, 10, true, true),
        (3, 12, true, false),
        (4, 4, false, false),
    ] {
        router.policy_mut().prefill.skip = skip;
        let mut job = text.clone();
        job.req_id = ReqId(id);
        job.media_spans.push(keel_router::MediaSpanInput {
            start_token: 0,
            end_token: end,
            media_id: [6; 16],
        });
        job.media_blobs.push(MediaBlobRef {
            worker_proc: "pp".into(),
            worker_ep: "pp".into(),
            worker_link_addr: None,
            blob_id: id,
            media_id: [6; 16],
            compressed_bytes: 42,
            target_width: 2,
            target_height: 2,
            grid_h: 1,
            grid_w: 1,
        });
        assert!(router.submit_job(job).accepted);
        router.step();
        let a = router.take_actions().pop().unwrap();
        if expect_bypass {
            let RouterAction::RunPrefill { cmd, .. } = a else {
                panic!("missing cached-media bypass: {a:?}")
            };
            assert!(cmd.local.is_some());
            assert!(cmd.job.media_blobs.is_empty());
            assert_eq!(cmd.job.media_spans.len(), 1);
            assert_eq!(cmd.matched_pages, 3);
            router.on_finish_lease(FinishLeaseMsg {
                output_keys: Vec::new(),
                outputs: 0,
                req_id: ReqId(id),
                lease: cmd.lease,
                error: None,
                physical_depth: 0,
                confirmed_tokens: 0,
            });
        } else {
            assert!(matches!(a, RouterAction::PrepareVision { .. }));
            router.cancel_job(ReqId(id));
        }
        assert_eq!(
            router
                .take_actions()
                .iter()
                .filter(|a| matches!(a, RouterAction::DropMedia{msg,..} if msg.blob_ids==[id]))
                .count(),
            1
        );
        assert!(!router.contains_request(ReqId(id)));
    }
}

#[test]
fn exhausted_first_candidate_yields_to_a_shorter_job_without_losing_fifo_age() {
    let mut policy = post_prefill_policy();
    policy.prefill.max_dispatch_per_tick = 1;
    policy.prefill.extra_pages = 0;
    let mut router = Router::new(policy, RouterConfig::default());
    router
        .register_node(
            RegisterNodeReq {
                proc_name: "fairness".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "loopback:fairness".into(),
                host_mem_bytes: 0,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: vec![],
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Hybrid,
                        tier: Some(TierId::new("fast")),
                        ep_name: "h0".into(),
                        capabilities: test_caps("test-model", 2),
                        slots_per_kind: vec![4, 2],
                        exports: vec![],
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    assert!(
        router
            .submit_job(make_job(1, "fast", vec![0; 8], vec![1, 2]))
            .accepted
    );
    router.step();
    let Some(RouterAction::RunPrefill { cmd: first, .. }) = router.take_actions().pop() else {
        panic!("first")
    };
    assert!(
        router
            .submit_job(make_job(2, "fast", vec![1; 16], vec![3, 4, 5, 6]))
            .accepted
    );
    assert!(
        router
            .submit_job(make_job(3, "fast", vec![2; 4], vec![7]))
            .accepted
    );
    router.step();
    assert_eq!(router.prefill_queue_len(), 2);
    // New arrivals must not extend the interval in which request 2 is excluded.
    assert!(
        router
            .submit_job(make_job(4, "fast", vec![3; 4], vec![8]))
            .accepted
    );
    router.step();
    let Some(RouterAction::RunPrefill { cmd: short, .. }) = router.take_actions().pop() else {
        panic!("short job blocked behind oversized candidate")
    };
    assert_eq!(short.job.req_id, ReqId(3));
    for cmd in [first, short] {
        router.on_finish_lease(FinishLeaseMsg {
            output_keys: Vec::new(),
            outputs: 0,
            req_id: cmd.job.req_id,
            lease: cmd.lease,
            error: None,
            physical_depth: 0,
            confirmed_tokens: 0,
        });
    }
    router.step();
    let Some(RouterAction::RunPrefill { cmd: long, .. }) = router.take_actions().pop() else {
        panic!("oldest job did not resume")
    };
    assert_eq!(long.job.req_id, ReqId(2));
    router.cancel_job(ReqId(4));
    router.on_finish_lease(FinishLeaseMsg {
        output_keys: Vec::new(),
        outputs: 0,
        req_id: ReqId(2),
        lease: long.lease,
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    assert_eq!(router.active_count(), 0);
    assert!(
        router
            .cache()
            .pool_occupancies()
            .iter()
            .all(|p| p.used == 0)
    );
}

#[test]
fn registered_gateway_binds_submission_and_cancel_to_the_issuing_endpoint() {
    use keel_router::wire::{
        CANCEL_JOB, CLAIM_GATEWAY, CancelJobMsg, GatewayClaim, REQUEST_BLOCK_BITS,
    };
    let link = Link::new(LinkConfig {
        name: "registered-gw".into(),
        ..Default::default()
    })
    .unwrap();
    let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let addr = router_ep.addr();
    let mut owner = link.endpoint("owner", EndpointOpts::default()).unwrap();
    let other = link.endpoint("other", EndpointOpts::default()).unwrap();
    let router = Router::new(default_policy(), RouterConfig::default());
    let mut service = RouterEndpoint::new(router, link.clone(), router_ep);
    let drive = |svc: &mut RouterEndpoint<_>| {
        for _ in 0..5 {
            link.poll();
            svc.poll();
        }
    };
    let claim = GatewayClaim {
        gateway_id: 42,
        instance: 98,
        previous: None,
    };
    let call_id = owner
        .call(addr, &CLAIM_GATEWAY, claim, CallOpts::default())
        .unwrap();
    drive(&mut service);
    let mut grant = None;
    while let Some(ev) = owner.poll() {
        if let Incoming::Reply { call, result } = ev
            && call == call_id
        {
            grant = Some(result.unwrap().take(&CLAIM_GATEWAY).unwrap().unwrap());
        }
    }
    let id = ReqId((grant.unwrap() << REQUEST_BLOCK_BITS) | 11);
    let mut job = make_job(id.0, "fast", vec![10; 4], vec![91]);
    job.ingress.proc_name = link.name().into();
    job.ingress.ep_id = owner.id().0;
    other
        .call(addr, &SUBMIT_JOB, job.clone(), CallOpts::default())
        .unwrap();
    drive(&mut service);
    assert!(!service.router().contains_request(id));
    owner
        .call(addr, &SUBMIT_JOB, job, CallOpts::default())
        .unwrap();
    drive(&mut service);
    assert!(service.router().contains_request(id));
    other
        .send(
            addr,
            &CANCEL_JOB,
            CancelJobMsg { req_id: id },
            SendOpts::default(),
        )
        .unwrap();
    drive(&mut service);
    assert!(service.router().contains_request(id));
    owner
        .send(
            addr,
            &CANCEL_JOB,
            CancelJobMsg { req_id: id },
            SendOpts::default(),
        )
        .unwrap();
    drive(&mut service);
    assert!(!service.router().contains_request(id));
}

#[test]
fn sharing_a_prefix_domain_does_not_authorize_incompatible_handoff_state() {
    let mut router = Router::new(
        default_policy(),
        RouterConfig {
            reject_when_no_healthy_replicas: true,
            ..Default::default()
        },
    );
    let p = test_caps("test-model", 4);
    let mut d = p.clone();
    d.extensions = serde_json::json!({ "handoff": format!("{:032x}", 987u128) });
    assert!(p.prefix_compatible(&d));
    assert!(!p.handoff_compatible(&d));
    let register = |name: &str, role: ReplicaRole, caps| RegisterNodeReq {
        proc_name: name.into(),
        control_ep: "node".into(),
        link_addr: None,
        transport_peer_addr: format!("loopback:{name}"),
        host_mem_bytes: 0,
        preprocess: None,
        frontier_pools: Vec::new(),
        host_pools: vec![],
        replicas: vec![ReplicaRegistration::Managed(
            keel_router::wire::ManagedRegistration {
                base_slots_per_kind: vec![],
                active_slots_per_kind: vec![],
                receipt: None,
                role,
                tier: role.can_decode().then(|| TierId::new("fast")),
                ep_name: "r0".into(),
                capabilities: caps,
                slots_per_kind: vec![8, 1],
                exports: Vec::new(),
            },
        )],
        node_id: None,
        incarnation: keel_router::IncarnationId::default(),
        assignment_generation: 0,
    };
    router
        .register_node(register("p", ReplicaRole::Prefill, p.clone()), None, None)
        .unwrap();
    router
        .register_node(register("d", ReplicaRole::Decode, d), None, None)
        .unwrap();
    assert!(router.cluster_info().routes.is_empty());
    assert!(
        !router
            .submit_job(make_job(1, "fast", vec![1; 4], vec![1]))
            .accepted
    );
    router
        .register_node(register("d2", ReplicaRole::Decode, p), None, None)
        .unwrap();
    assert_eq!(router.cluster_info().routes.len(), 1);
    assert!(
        router
            .submit_job(make_job(2, "fast", vec![1; 4], vec![1]))
            .accepted
    );
}

#[path = "qos/capacity.rs"]
mod capacity;

#[test]
fn maintenance_cannot_take_the_policy_from_a_router_with_queued_work() {
    use keel_runtime::{LoopConfig, LoopId, Runtime};

    let link = Link::new(LinkConfig {
        name: "usage-drain".into(),
        ..Default::default()
    })
    .unwrap();
    let endpoint = link.endpoint("router", EndpointOpts::default()).unwrap();
    let mut router = Router::new(default_policy(), RouterConfig::default())
        .with_usage_policy(TestUsage::default());
    assert!(
        router
            .submit_job(make_job(17, "fast", vec![42; 8], vec![4, 5]))
            .accepted
    );
    let (source, drain) = keel_router::RouterSource::new(
        RouterEndpoint::new(router, link, endpoint),
        Duration::from_millis(1),
    )
    .with_usage_drain();
    let runtime = Runtime::builder()
        .add_loop(LoopConfig::thread("drain-test"))
        .build()
        .unwrap();
    let handle = runtime
        .loop_handle(LoopId(0))
        .attach_blocking(source)
        .unwrap();
    let Err(error) = drain.drain(&handle, Duration::from_millis(30)) else {
        panic!("an unfinished request cannot be checkpointed");
    };
    assert_eq!(error.kind(), std::io::ErrorKind::TimedOut);
    handle.detach();
    runtime.shutdown();
}

#[test]
fn blocked_prefill_observes_again_before_committing_once() {
    blocked_prefill(Delivery::Send);
}

#[test]
fn blocked_prefill_expires_without_committing_or_waiting_for_lease_ack() {
    blocked_prefill(Delivery::Timeout);
}

#[test]
fn blocked_prefill_cancel_releases_workspace_before_link_wakes() {
    blocked_prefill(Delivery::Cancel);
}

enum Delivery {
    Send,
    Timeout,
    Cancel,
}

fn blocked_prefill(delivery: Delivery) {
    use keel_link::{DialSpec, Limits, LinkAddr, Message, Retry};
    use std::time::Instant;

    let a = Link::new(LinkConfig {
        name: "usage-source".into(),
        limits: Limits {
            send_high_water: 4096,
            ..Default::default()
        },
        ..Default::default()
    })
    .unwrap();
    let b = Link::new(LinkConfig {
        name: "usage-sink".into(),
        listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
        ..Default::default()
    })
    .unwrap();
    let receiver = b.endpoint("ctrl", Default::default()).unwrap();
    let peer = a
        .dial(DialSpec {
            name: b.name().into(),
            addr: b.local_addr().unwrap(),
            retry: Retry::Never,
        })
        .unwrap();
    let until = Instant::now() + Duration::from_secs(3);
    while a.session(peer).is_none() || b.session(b.peer(a.name())).is_none() {
        a.poll();
        b.poll();
        assert!(Instant::now() < until);
    }
    let addr = keel_link::Addr {
        peer,
        ep: receiver.id(),
    };
    let cfg = RouterConfig {
        queue_timeout: match delivery {
            Delivery::Send | Delivery::Cancel => Duration::ZERO,
            Delivery::Timeout => Duration::from_millis(100),
        },
        reclaim_interval: Duration::ZERO,
        heartbeat_timeout: None,
        ..Default::default()
    };
    let mut router = Router::new(default_policy(), cfg).with_usage_policy(TestUsage::default());
    let registration = router
        .register_node(
            RegisterNodeReq {
                proc_name: b.name().into(),
                control_ep: "ctrl".into(),
                link_addr: None,
                transport_peer_addr: "loopback:h".into(),
                host_mem_bytes: 0,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Hybrid,
                        tier: Some(TierId::new("fast")),
                        ep_name: "hybrid".into(),
                        capabilities: test_caps("test-model", 4),
                        slots_per_kind: vec![16, 4],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: Default::default(),
                assignment_generation: 0,
            },
            Some(peer),
            Some(addr),
        )
        .unwrap();
    let endpoint = a.endpoint("router", Default::default()).unwrap();
    let mut service = RouterEndpoint::new(router, a.clone(), endpoint);
    let fill: Message<Vec<u8>> = Message::new("usage-test-fill", 1);
    service
        .endpoint()
        .send(
            addr,
            &fill,
            vec![0; 4000],
            SendOpts {
                prio: Prio::Normal,
                flush: Flush::Defer,
            },
        )
        .unwrap();
    let mut gateway = a.endpoint("gateway", Default::default()).unwrap();
    let mut request = make_job(8, "fast", vec![1; 8], vec![101, 102]);
    request.ingress = IngressReturn {
        proc_name: a.name().into(),
        ep_id: gateway.id().0,
        link_addr: None,
    };
    request.billing = keel_router::BillingIdentity::Explicit(BillSalt(13));
    assert!(service.router_mut().submit_job(request).accepted);
    service.poll();
    let status = service.router().admin_cluster_status();
    let group = &status.cache_usage[0];
    assert_eq!(
        (group.inflight, group.observations, group.commits),
        (1, 1, 0)
    );
    assert_eq!(
        service
            .router_mut()
            .on_trim_salt(&TrimSaltReq {
                salt: BillSalt(13),
                max_records: 0,
                max_pages: 0,
                ttl_ms: None,
            })
            .pages,
        0
    );
    let rep = &registration.replicas[0];
    match delivery {
        Delivery::Send => {}
        Delivery::Cancel => service.router_mut().cancel_job(ReqId(8)),
        Delivery::Timeout => {
            let deadline = service.router().next_deadline().unwrap();
            std::thread::sleep(deadline.saturating_duration_since(Instant::now()));
            service.poll();
            let Some(Incoming::Message(env)) = gateway.poll() else {
                panic!("missing timeout");
            };
            let msg = env.take(&keel_router::wire::JOB_FAILED).unwrap();
            assert_eq!(msg.req_id, ReqId(8));
            assert_eq!(msg.error.code, "prefill_queue_timeout");
        }
    }
    if !matches!(delivery, Delivery::Send) {
        let router = service.router();
        assert_eq!(router.next_deadline(), None);
        assert_eq!(router.active_count(), 0);
        assert_eq!(
            router
                .cache()
                .pool_available_min(rep.workspace().unwrap().workspace_pool),
            Some(16)
        );
        let res = &router.resources()[&rep.replica_id];
        assert_eq!(
            (
                res.active_prefills,
                res.active_decodes,
                res.active_prefill_pages
            ),
            (0, 0, 0)
        );
        let group = &router.admin_cluster_status().cache_usage[0];
        assert_eq!((group.inflight, group.commits, group.finishes), (0, 0, 1));
        assert_eq!(
            group.failed,
            u64::from(matches!(delivery, Delivery::Timeout))
        );
        assert_eq!(
            group.cancelled,
            u64::from(matches!(delivery, Delivery::Cancel))
        );
        a.flush();
        service.poll();
        assert_eq!(service.pending_actions_len(), 0);
        assert!(gateway.poll().is_none());
        return;
    }
    a.flush();
    service.poll();
    let status = service.router().admin_cluster_status();
    let group = &status.cache_usage[0];
    assert_eq!(
        (group.inflight, group.observations, group.commits),
        (1, 2, 1)
    );
    service.router_mut().cancel_job(ReqId(8));
    assert_eq!(
        service
            .router_mut()
            .on_trim_salt(&TrimSaltReq {
                salt: BillSalt(13),
                max_records: 0,
                max_pages: 0,
                ttl_ms: None,
            })
            .pages,
        2
    );
}

#[path = "qos/cache_schema.rs"]
mod cache_schema;

#[test]
fn retire_batch_withdraws_all_candidates_before_retry_and_ignores_duplicates() {
    use keel_router::router::NodeLossReason;
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let register = |router: &mut Router<_>, name: &str| {
        router
            .register_node(
                RegisterNodeReq {
                    proc_name: name.into(),
                    control_ep: "node".into(),
                    link_addr: None,
                    transport_peer_addr: "loopback:test".into(),
                    host_mem_bytes: 1024,
                    preprocess: None,
                    frontier_pools: Vec::new(),
                    host_pools: vec![],
                    replicas: vec![ReplicaRegistration::Managed(
                        keel_router::wire::ManagedRegistration {
                            base_slots_per_kind: vec![],
                            active_slots_per_kind: vec![],
                            receipt: None,
                            role: ReplicaRole::Prefill,
                            tier: None,
                            ep_name: "p".into(),
                            capabilities: test_caps("test-model", 4),
                            slots_per_kind: vec![16, 4],
                            exports: vec![],
                        },
                    )],
                    node_id: None,
                    incarnation: keel_router::IncarnationId(12),
                    assignment_generation: 0,
                },
                None,
                None,
            )
            .unwrap()
    };
    let a = register(&mut router, "first");
    let b = register(&mut router, "second");
    assert!(
        router
            .submit_job(make_job(1, "fast", vec![1; 8], vec![1, 2]))
            .accepted
    );
    router.step();
    assert_eq!(router.active_count(), 1);

    let lost = [b.node_id, a.node_id, a.node_id, NodeId(u32::MAX)];
    router.retire_nodes(&lost, NodeLossReason::HeartbeatTimeout);
    assert_eq!(router.prefill_queue_len(), 0);
    assert_eq!(router.active_count(), 0);
    assert!(router.resources().is_empty());
    assert!(router.cache().pool_occupancies().is_empty());
    let actions = router.take_actions();
    assert_eq!(
        actions
            .iter()
            .filter(|a| matches!(a, RouterAction::JobFailed { .. }))
            .count(),
        1
    );
    assert!(
        !actions
            .iter()
            .any(|a| matches!(a, RouterAction::RunPrefill { .. }))
    );
    let reports = router.retired_nodes();
    assert_eq!(reports.len(), 2);
    assert!(
        reports
            .iter()
            .all(|r| r.reason == NodeLossReason::HeartbeatTimeout
                && r.pending_io == 0
                && r.regions_removed == 2
                && r.replicas_removed == 1)
    );
    assert_eq!(reports.iter().map(|r| r.requests_failed).sum::<u64>(), 1);

    let replacement = register(&mut router, "first");
    router.retire_nodes(&lost, NodeLossReason::PeerDisconnected);
    assert_eq!(router.retired_nodes(), reports);
    assert_eq!(
        router.cluster().node_by_name("first"),
        Some(replacement.node_id)
    );
    let id = replacement.replicas[0].replica_id;
    assert!(router.cluster().replica(id).unwrap().healthy);
    assert!(
        router
            .cache()
            .region_domain(a.replicas[0].workspace().unwrap().workspace_regions[0])
            .is_none()
    );
    assert!(
        router
            .cache()
            .region_domain(
                replacement.replicas[0]
                    .workspace()
                    .unwrap()
                    .workspace_regions[0]
            )
            .is_some()
    );
}

#[test]
fn seal_range_idempotent_multi_batch_and_d_before_p_completion() {
    run_seal_order("complete");
}

#[test]
fn seal_range_rejected_after_finish_releases_lease() {
    run_seal_order("rejected");
}

#[test]
fn seal_range_early_finish_then_handoff_failure_releases_lease() {
    run_seal_order("failed");
}

#[test]
fn seal_range_wrong_owner_and_unconfirmed_tail_cannot_publish() {
    run_seal_order("invalid");
}

#[test]
fn seal_range_cancel_after_early_finish_waits_for_producer() {
    run_seal_order("cancel");
}

#[test]
fn frontier_reservation_is_lease_bound_and_returned_on_lost_reply() {
    run_seal_order("lost_frontier");
}

#[test]
fn frontier_late_load_ack_does_not_release_the_output_source() {
    run_seal_order("late_load");
}

#[test]
fn decode_finish_does_not_wait_for_background_prompt_copy() {
    run_seal_order("independent_capture");
}

fn run_seal_order(case: &str) {
    use keel_router::wire::{SealRangeMsg, SealRejectReason};

    let caps = test_caps("test-model", 4);
    let domain = CacheDomain::from_capabilities(&caps);
    let mut router = Router::new(
        default_policy(),
        RouterConfig {
            min_gather_tokens: 0,
            ..RouterConfig::default()
        },
    );
    let _p_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p-d-before-p".into(),
                control_ep: "node-p".into(),
                link_addr: None,
                transport_peer_addr: "203.0.113.161:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps.clone(),
                        slots_per_kind: vec![32, 8],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let d_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "d-d-before-p".into(),
                control_ep: "node-d".into(),
                link_addr: None,
                transport_peer_addr: "203.0.113.162:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("fast")),
                        ep_name: "d0".into(),
                        capabilities: caps,
                        slots_per_kind: vec![32, 8],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let d_ws = d_reg.replicas[0]
        .workspace()
        .unwrap()
        .workspace_regions
        .clone();

    // Submit a 2-prompt-page job [2001, 2002] and bind D early.
    let mut job = make_job(1, "fast", vec![1; 10], vec![2001, 2002]);
    job.max_new_tokens = 12;
    assert!(router.submit_job(job).accepted);
    let actions = dispatch_with_worker_lead(&mut router);
    let p_lease = match &actions[0] {
        RouterAction::RunPrefill { cmd, .. } => cmd.lease,
        other => panic!("unexpected {other:?}"),
    };
    let d_lease = match &actions[1] {
        RouterAction::PrepareDecode { cmd, .. } => cmd.lease,
        other => panic!("unexpected {other:?}"),
    };
    if case == "lost_frontier" {
        use keel_router::wire::{ReserveFrontierWireOutcome as Outcome, ReserveFrontierWireReq};
        let owner = _p_reg.node_id;
        router
            .cache_mut()
            .register_frontier_pool(
                &domain,
                owner,
                keel_router::CacheTier::HostLocal,
                1,
                4096,
                4096,
                &[KindId(0), KindId(1)],
            )
            .unwrap();
        let req = ReserveFrontierWireReq {
            req_id: ReqId(1),
            lease: p_lease,
            domain: domain.clone(),
            point: keel_pages::FrontierPoint::Prompt,
            format: 3,
            tp_layout: keel_pages::TpLayout {
                rank_count: 1,
                layout_tag: 0,
            },
            position: 10,
            epoch: 0,
            preferred_tier: keel_pages::FrontierRouteTier::HostLocal,
            allow_host_pool_fallback: false,
            need_src_state_slot: false,
        };
        assert!(matches!(
            router
                .on_reserve_frontier(d_reg.node_id, req.clone())
                .outcome,
            Outcome::Rejected(_)
        ));
        let Outcome::Reserved(grant) = router.on_reserve_frontier(owner, req.clone()).outcome
        else {
            panic!("missing reservation")
        };
        assert_eq!(grant.scope, keel_pages::Salt::new(1, b"tenant-1").0);
        router.on_prefill_handoff_sent(PrefillHandoffSentMsg {
            manifest: [0; 32],
            req_id: ReqId(1),
            prefill_lease: p_lease,
            decode_lease: d_lease,
            sealed: vec![],
            sealed_pages: 0,
            ok: false,
            error: Some("producer abandoned grant".into()),
            relay_commit: None,
        });
        let (next, _) = router
            .cache_mut()
            .reserve_frontier(
                &domain,
                keel_pages::ReserveFrontierReq {
                    point: req.point,
                    scope: grant.scope,
                    format: req.format,
                    tp_layout: req.tp_layout,
                    position: 10,
                    epoch: 1,
                    preferred_tier: req.preferred_tier,
                    preferred_node: None,
                    allow_host_pool_fallback: false,
                },
            )
            .unwrap();
        let keel_pages::ReserveFrontierOutcome::Reserved(new) = next else {
            panic!("lost reply leaked the only host slot")
        };
        assert_ne!(new.alloc.generation, grant.reservation.alloc.generation);
        router
            .cache_mut()
            .abort_frontier_write(&domain, new, true)
            .unwrap();
        return;
    }
    let pool = router
        .cluster()
        .replica(d_reg.replicas[0].replica_id)
        .unwrap()
        .workspace_pool;
    let before = router.cache().pool_handoff_available(pool).unwrap();
    router.on_handoff_state_loaded(keel_router::wire::HandoffStateLoadedMsg {
        req_id: ReqId(99),
        lease: d_lease,
    });
    assert_eq!(router.cache().pool_handoff_available(pool), Some(before));
    router.on_handoff_state_loaded(keel_router::wire::HandoffStateLoadedMsg {
        req_id: ReqId(1),
        lease: d_lease,
    });
    assert_eq!(
        router.cache().pool_handoff_available(pool),
        Some(before + 1)
    );
    if case == "late_load" {
        use keel_router::wire::{ReserveFrontierWireOutcome, ReserveFrontierWireReq};
        router
            .cache_mut()
            .register_frontier_pool(
                &domain,
                d_reg.node_id,
                keel_router::CacheTier::HostLocal,
                1,
                4096,
                4096,
                &[KindId(0), KindId(1)],
            )
            .unwrap();
        let reply = router.on_reserve_frontier(
            d_reg.node_id,
            ReserveFrontierWireReq {
                req_id: ReqId(1),
                lease: d_lease,
                domain,
                point: keel_pages::FrontierPoint::Output,
                format: 3,
                tp_layout: keel_pages::TpLayout {
                    rank_count: 1,
                    layout_tag: 0,
                },
                position: 11,
                epoch: 0,
                preferred_tier: keel_pages::FrontierRouteTier::HostLocal,
                allow_host_pool_fallback: false,
                need_src_state_slot: true,
            },
        );
        assert!(matches!(
            reply.outcome,
            ReserveFrontierWireOutcome::Reserved(_)
        ));
        assert_eq!(router.cache().pool_handoff_available(pool), Some(before));
        router.on_handoff_state_loaded(keel_router::wire::HandoffStateLoadedMsg {
            req_id: ReqId(1),
            lease: d_lease,
        });
        assert_eq!(router.cache().pool_handoff_available(pool), Some(before));
        return;
    }

    // Grow D's lease so it has room for 2 prompt pages + 3 generated pages (total 5).
    router.cache_mut().grow(d_lease, 4).unwrap();

    if case == "invalid" {
        let mut range = SealRangeMsg {
            req_id: ReqId(99),
            lease: d_lease,
            epoch: 0,
            start_depth: 0,
            predecessor: None,
            predecessor_incarnation: None,
            pages: vec![(PageKey(1001), vec![])],
            confirmed_tokens: 4,
            terminal: false,
        };
        assert!(
            router
                .on_seal_range(range.clone())
                .unwrap()
                .rejected
                .is_some()
        );
        range.req_id = ReqId(1);
        range.lease = p_lease;
        range.confirmed_tokens = 3;
        assert!(router.on_seal_range(range).unwrap().rejected.is_some());
        assert!(!router.cache().has_page(&domain, PageKey(1001)));
        return;
    }

    // P seals prompt pages [2001, 2002] via SealRange, and replays identically (idempotent).
    let p_range = SealRangeMsg {
        req_id: ReqId(1),
        lease: p_lease,
        epoch: 0,
        start_depth: 0,
        predecessor: None,
        predecessor_incarnation: None,
        pages: vec![(PageKey(2001), Vec::new()), (PageKey(2002), Vec::new())],
        confirmed_tokens: 8,
        terminal: false,
    };
    let p_ack = router.on_seal_range(p_range.clone()).unwrap();
    assert_eq!(p_ack.sealed_depth, 2);
    assert_eq!(p_ack.sealed_key, Some(PageKey(2002)));
    assert!(p_ack.sealed_incarnation > 0);
    assert_eq!(p_ack.rejected, None);
    let p_dup = router.on_seal_range(p_range).unwrap();
    assert_eq!(p_dup, p_ack);
    let _ = router.take_actions();

    // FORCE D-BEFORE-P COMPLETION:
    // D sends 2 multi-batch SealRange frames for generated pages [2003, 2004] and [2005],
    // AND sends FinishLease BEFORE P's PrefillHandoffSent arrives!
    assert!(
        router
            .on_seal_range(SealRangeMsg {
                req_id: ReqId(1),
                lease: d_lease,
                epoch: 0,
                start_depth: 2,
                predecessor: Some(PageKey(2002)),
                predecessor_incarnation: None,
                pages: vec![(PageKey(2003), Vec::new()), (PageKey(2004), Vec::new())],
                confirmed_tokens: 20,
                terminal: false,
            })
            .is_none(),
        "early D SealRange must park under binding until P commit resolves"
    );
    assert!(
        router
            .on_seal_range(SealRangeMsg {
                req_id: ReqId(1),
                lease: d_lease,
                epoch: 0,
                start_depth: 4,
                predecessor: Some(PageKey(2004)),
                predecessor_incarnation: None,
                pages: vec![(PageKey(2005), Vec::new())],
                confirmed_tokens: 21,
                terminal: true,
            })
            .is_none()
    );
    router.on_finish_lease(FinishLeaseMsg {
        outputs: 12,
        req_id: ReqId(1),
        lease: d_lease,
        error: None,
        physical_depth: 5,
        confirmed_tokens: 21,
        output_keys: Vec::new(),
    });
    // D's live sequence slot charge is retired immediately, while D's KV lease stays parked!
    assert_eq!(router.active_count(), 1);
    assert!(router.cache().lease_depth(d_lease).is_some());

    if case == "cancel" {
        router.cancel_job(ReqId(1));
        assert!(router.cache().lease_depth(d_lease).is_some());
    }
    if case == "failed" || case == "cancel" {
        router.on_prefill_handoff_sent(PrefillHandoffSentMsg {
            manifest: [0; 32],
            req_id: ReqId(1),
            prefill_lease: p_lease,
            decode_lease: d_lease,
            sealed: Vec::new(),
            sealed_pages: 0,
            ok: false,
            error: Some("handoff failed".to_owned()),
            relay_commit: None,
        });
        assert_eq!(router.active_count(), 0);
        assert!(router.cache().lease_depth(d_lease).is_none());
        return;
    }

    // Now P's PrefillHandoffSent arrives -> drains P verified copies, BOTH parked D SealRanges,
    // emits SealProgress for each, and settles the parked FinishLease!
    let report = PrefillHandoffSentMsg {
        manifest: [0; 32],
        req_id: ReqId(1),
        prefill_lease: p_lease,
        decode_lease: d_lease,
        sealed: Vec::new(),
        sealed_pages: 2,
        ok: true,
        error: None,
        relay_commit: None,
    };
    if case == "independent_capture" {
        use keel_router::wire::FrontierProducer;
        let producer = _p_reg.node_id;
        router.on_frontier_producer(producer, FrontierProducer::Sent(report));
        assert_eq!(router.active_count(), 0);
        assert!(router.cache().lease_depth(d_lease).is_none());
        assert!(router.cache().lease_depth(p_lease).is_some());
        let drained = FrontierProducer::Drained {
            req_id: ReqId(1),
            lease: p_lease,
        };
        router.on_frontier_producer(d_reg.node_id, drained.clone());
        assert!(router.cache().lease_depth(p_lease).is_some());
        router.on_frontier_producer(producer, drained.clone());
        router.on_frontier_producer(producer, drained);
        assert!(router.cache().lease_depth(p_lease).is_none());
    } else {
        router.on_prefill_handoff_sent(report);
    }
    assert_eq!(router.active_count(), 0);
    let progress_msgs: Vec<_> = router
        .take_actions()
        .into_iter()
        .filter_map(|a| match a {
            RouterAction::SealProgress { msg, .. } if msg.lease == d_lease => Some(msg),
            _ => None,
        })
        .collect();
    assert_eq!(progress_msgs.len(), 2);
    assert_eq!(progress_msgs[0].sealed_depth, 4);
    assert_eq!(progress_msgs[0].rejected, None);
    assert_eq!(progress_msgs[1].sealed_depth, 5);
    assert_eq!(progress_msgs[1].sealed_key, Some(PageKey(2005)));
    assert_eq!(progress_msgs[1].rejected, None);

    // ALL 5 pages (2 prompt + 3 generated) are physically cached on D!
    let hit = router.cache().query_prefix(
        &domain,
        &[
            PageKey(2001),
            PageKey(2002),
            PageKey(2003),
            PageKey(2004),
            PageKey(2005),
        ],
        &[],
        Some(&d_ws),
    );
    assert_eq!(hit.usable_pages, 5);
    assert_eq!(hit.local_pages, 5);

    // Also test stale epoch rejection & out-of-order FinishLease parking in Generation!
    let job2 = make_job(2, "fast", vec![2; 8], vec![2001, 2002]);
    assert!(router.submit_job(job2).accepted);
    let actions2 = dispatch_with_worker_lead(&mut router);
    let p2 = match &actions2[0] {
        RouterAction::RunPrefill { cmd, .. } => cmd.lease,
        other => panic!("unexpected {other:?}"),
    };
    let d2 = match &actions2[1] {
        RouterAction::PrepareDecode { cmd, .. } => cmd.lease,
        other => panic!("unexpected {other:?}"),
    };
    router.cache_mut().grow(d2, 4).unwrap();
    router.on_prefill_handoff_sent(PrefillHandoffSentMsg {
        manifest: [0; 32],
        req_id: ReqId(2),
        prefill_lease: p2,
        decode_lease: d2,
        sealed: Vec::new(),
        sealed_pages: 2,
        ok: true,
        error: None,
        relay_commit: None,
    });
    let _ = router.take_actions();
    // Advance epoch to 2 with page 2006.
    let ack2 = router
        .on_seal_range(SealRangeMsg {
            req_id: ReqId(2),
            lease: d2,
            epoch: 2,
            start_depth: 2,
            predecessor: Some(PageKey(2002)),
            predecessor_incarnation: None,
            pages: vec![(PageKey(2006), Vec::new())],
            confirmed_tokens: 12,
            terminal: false,
        })
        .unwrap();
    assert_eq!(ack2.sealed_depth, 3);
    assert_eq!(ack2.rejected, None);
    // Stale epoch 1 cannot advance the chain!
    let stale = router
        .on_seal_range(SealRangeMsg {
            req_id: ReqId(2),
            lease: d2,
            epoch: 1,
            start_depth: 3,
            predecessor: Some(PageKey(2006)),
            predecessor_incarnation: None,
            pages: vec![(PageKey(2007), Vec::new())],
            confirmed_tokens: 16,
            terminal: true,
        })
        .unwrap();
    assert_eq!(stale.sealed_depth, 3);
    assert_eq!(stale.rejected, Some((3, SealRejectReason::StaleEpoch)));

    // FinishLease expecting depth 4 parks until SealRange arrives with epoch 2!
    router.on_finish_lease(FinishLeaseMsg {
        outputs: 8,
        req_id: ReqId(2),
        lease: d2,
        error: None,
        physical_depth: 4,
        confirmed_tokens: 16,
        output_keys: Vec::new(),
    });
    assert_eq!(router.active_count(), 1);
    if case == "rejected" {
        let reply = router
            .on_seal_range(SealRangeMsg {
                req_id: ReqId(2),
                lease: d2,
                epoch: 2,
                start_depth: 3,
                predecessor: Some(PageKey(2006)),
                predecessor_incarnation: Some(ack2.sealed_incarnation + 1),
                pages: vec![(PageKey(2007), vec![])],
                confirmed_tokens: 16,
                terminal: true,
            })
            .unwrap();
        assert!(reply.rejected.is_some());
        assert_eq!(router.active_count(), 0);
        assert!(router.cache().lease_depth(d2).is_none());
        assert!(!router.cache().has_page(&domain, PageKey(2007)));
        return;
    }
    let final_ack = router
        .on_seal_range(SealRangeMsg {
            req_id: ReqId(2),
            lease: d2,
            epoch: 2,
            start_depth: 3,
            predecessor: Some(PageKey(2006)),
            predecessor_incarnation: Some(ack2.sealed_incarnation),
            pages: vec![(PageKey(2007), Vec::new())],
            confirmed_tokens: 16,
            terminal: true,
        })
        .unwrap();
    assert_eq!(final_ack.sealed_depth, 4);
    assert_eq!(final_ack.rejected, None);
    assert_eq!(router.active_count(), 0);
    assert!(router.cache().has_page(&domain, PageKey(2007)));
}

#[test]
fn seal_range_canonical_conflict_keeps_first_writer_and_blocks_dependent_pages() {
    use keel_router::wire::{SealRangeMsg, SealRejectReason};

    let mut router = Router::new(
        default_policy(),
        RouterConfig {
            min_gather_tokens: 0,
            ..RouterConfig::default()
        },
    );
    let caps = test_caps("test-model", 4);
    let domain = CacheDomain::from_capabilities(&caps);
    let _node = router
        .register_node(
            RegisterNodeReq {
                proc_name: "hybrid-conflict".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: "192.0.2.129:9000".into(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                frontier_pools: Vec::new(),
                host_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Hybrid,
                        tier: Some(TierId::new("fast")),
                        ep_name: "h0".into(),
                        capabilities: caps,
                        slots_per_kind: vec![32, 8],
                        exports: Vec::new(),
                    },
                )],
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();

    // Admit two concurrent independent hybrid leases sharing the same empty prefix.
    assert!(
        router
            .submit_job(make_job(1, "fast", vec![1; 8], vec![5001, 5002]))
            .accepted
    );
    assert!(
        router
            .submit_job(make_job(2, "fast", vec![1; 8], vec![5001, 5002]))
            .accepted
    );
    router.step();
    let actions = router.take_actions();
    let mut leases = Vec::new();
    for a in actions {
        if let RouterAction::RunPrefill { cmd, .. } = a {
            leases.push((cmd.job.req_id, cmd.lease));
        }
    }
    assert_eq!(leases.len(), 2);
    let (req1, lease1) = leases[0];
    let (req2, lease2) = leases[1];
    router.cache_mut().grow(lease1, 4).unwrap();
    router.cache_mut().grow(lease2, 4).unwrap();

    // Writer 1 seals PageKey(5001) and PageKey(5002) first — becomes canonical.
    let ack1 = router
        .on_seal_range(SealRangeMsg {
            req_id: req1,
            lease: lease1,
            epoch: 0,
            start_depth: 0,
            predecessor: None,
            predecessor_incarnation: None,
            pages: vec![(PageKey(5001), Vec::new()), (PageKey(5002), Vec::new())],
            confirmed_tokens: 8,
            terminal: false,
        })
        .unwrap();
    assert_eq!(ack1.sealed_depth, 2);
    assert_eq!(ack1.rejected, None);
    let canonical_inc = router
        .cache()
        .page_incarnation(&domain, PageKey(5001))
        .unwrap();

    // Writer 2 independently computed PageKey(5001) and tries to seal [5001, 5099]:
    // first-writer canonical policy rejects PageKey(5001) with CanonicalConflict and does
    // NOT publish dependent PageKey(5099).
    let ack2 = router
        .on_seal_range(SealRangeMsg {
            req_id: req2,
            lease: lease2,
            epoch: 0,
            start_depth: 0,
            predecessor: None,
            predecessor_incarnation: None,
            pages: vec![(PageKey(5001), Vec::new()), (PageKey(5099), Vec::new())],
            confirmed_tokens: 8,
            terminal: true,
        })
        .unwrap();
    assert_eq!(ack2.sealed_depth, 0);
    assert_eq!(
        ack2.rejected,
        Some((0, SealRejectReason::CanonicalConflict))
    );
    assert_eq!(
        router.cache().page_incarnation(&domain, PageKey(5001)),
        Some(canonical_inc)
    );
    assert!(!router.cache().has_page(&domain, PageKey(5099)));

    // Losing writer still finishes privately cleanly via FinishLease even though physical_depth > 0.
    router.on_finish_lease(FinishLeaseMsg {
        outputs: 4,
        req_id: req2,
        lease: lease2,
        error: None,
        physical_depth: 2,
        confirmed_tokens: 8,
        output_keys: Vec::new(),
    });
    assert_eq!(router.active_count(), 1);

    // Writer 1 continues publishing generated page 5003 and finishes cleanly.
    let ack1_term = router
        .on_seal_range(SealRangeMsg {
            req_id: req1,
            lease: lease1,
            epoch: 0,
            start_depth: 2,
            predecessor: Some(PageKey(5002)),
            predecessor_incarnation: Some(ack1.sealed_incarnation),
            pages: vec![(PageKey(5003), Vec::new())],
            confirmed_tokens: 12,
            terminal: true,
        })
        .unwrap();
    assert_eq!(ack1_term.sealed_depth, 3);
    assert_eq!(ack1_term.rejected, None);
    router.on_finish_lease(FinishLeaseMsg {
        outputs: 4,
        req_id: req1,
        lease: lease1,
        error: None,
        physical_depth: 3,
        confirmed_tokens: 12,
        output_keys: Vec::new(),
    });
    assert_eq!(router.active_count(), 0);
    assert!(router.cache().has_page(&domain, PageKey(5003)));
    // Prompt was 8 tokens with page_tokens=4 (prompt_full_pages=2), so pure prompt pages 5001/5002
    // must NOT count as generated pages; only generated page 5003 counts (== 1).
    assert_eq!(router.frontier_metrics().generated_pages_sealed, 1);
}

#[test]
fn quarantined_decode_replica_fails_inflight_requests_and_aborts_frontier_writes() {
    use keel_router::wire::{
        FrontierPoolRegistration, ManagedRegistration, ReserveFrontierWireOutcome,
        ReserveFrontierWireReq,
    };
    use keel_router::{HeartbeatOutcome, IncarnationId, StorageScope};

    let mut router = Router::new(
        default_policy(),
        RouterConfig {
            min_gather_tokens: 0,
            ..RouterConfig::default()
        },
    );
    let caps = test_caps("test-model", 4);
    let domain = CacheDomain::from_capabilities(&caps);

    let p_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p-node".into(),
                control_ep: "node-p".into(),
                link_addr: None,
                transport_peer_addr: "203.0.113.177:9000".into(),
                host_mem_bytes: 16 << 30,
                preprocess: None,
                host_pools: Vec::new(),
                frontier_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(ManagedRegistration {
                    base_slots_per_kind: vec![],
                    active_slots_per_kind: vec![],
                    receipt: None,
                    ep_name: "p0".into(),
                    role: ReplicaRole::Prefill,
                    tier: None,
                    capabilities: caps.clone(),
                    slots_per_kind: vec![64, 8],
                    exports: Vec::new(),
                })],
                node_id: None,
                incarnation: IncarnationId(1),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let d_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "d-node".into(),
                control_ep: "node-d".into(),
                link_addr: None,
                transport_peer_addr: "203.0.113.178:9000".into(),
                host_mem_bytes: 16 << 30,
                preprocess: None,
                host_pools: Vec::new(),
                frontier_pools: vec![FrontierPoolRegistration {
                    tier: CacheTier::HostLocal,
                    domain: domain.clone(),
                    groups: 8,
                    group_bytes: 4 << 20,
                    actual_bytes: 32 << 20,
                    requested_bytes: 32 << 20,
                    kinds: vec![KindId(0), KindId(1)],
                    exports: Vec::new(),
                    scope: StorageScope::Local,
                }],
                replicas: vec![ReplicaRegistration::Managed(ManagedRegistration {
                    base_slots_per_kind: vec![],
                    active_slots_per_kind: vec![],
                    receipt: None,
                    ep_name: "d0".into(),
                    role: ReplicaRole::Decode,
                    tier: Some(TierId::new("fast")),
                    capabilities: caps.clone(),
                    slots_per_kind: vec![64, 8],
                    exports: Vec::new(),
                })],
                node_id: None,
                incarnation: IncarnationId(1),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let d_replica = d_reg.replicas[0].replica_id;
    let d_pool = match d_reg.replicas[0].resources {
        keel_router::wire::RegisteredResources::Managed(ref w) => w.workspace_pool,
        _ => unreachable!(),
    };
    let initial_free = router.cache().pool_available_min(d_pool).unwrap();

    // Submit 4 requests, complete Prefill, and transition all 4 to active Decode (`Generation`).
    let mut decode_leases = Vec::new();
    for i in 1..=4u64 {
        assert!(
            router
                .submit_job(make_job(
                    i,
                    "fast",
                    vec![i as u32; 8],
                    vec![u128::from(100 * i), u128::from(100 * i + 1)]
                ))
                .accepted
        );
    }
    router.step();
    let prefill_cmds: Vec<_> = router
        .take_actions()
        .into_iter()
        .filter_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } => Some(cmd),
            _ => None,
        })
        .collect();
    assert_eq!(prefill_cmds.len(), 4);
    for cmd in prefill_cmds {
        router.on_prefill_done(PrefillDoneMsg {
            handoff: HandoffDesc {
                req_id: cmd.job.req_id,
                prefill_node: p_reg.node_id,
                prefill_replica: p_reg.replicas[0].replica_id,
                prefill_lease: cmd.lease,
                sealed_pages: 2,
                tail_pages: Vec::new(),
                state_slots: Vec::new(),
                first_token: 42,
                first_token_logprob: None,
                prompt_usage: PromptUsage::default(),
            },
            sealed: vec![
                (cmd.job.page_keys[0], Vec::new()),
                (cmd.job.page_keys[1], Vec::new()),
            ],
            error: None,
        });
    }
    router.step();
    for action in router.take_actions() {
        if let RouterAction::StartDecode { cmd, .. } = action {
            router.on_kv_loaded(KvLoadedMsg {
                req_id: cmd.job.req_id,
                ticket: cmd.load_ticket,
                handoff: Some(keel_engine_protocol::TransferId(cmd.lease.0)),
                ok: true,
                error: None,
            });
            decode_leases.push((cmd.job.req_id, cmd.lease));
        }
    }
    assert_eq!(decode_leases.len(), 4);
    assert_eq!(router.active_count(), 4);

    // Reserve an active optional frontier write for Decode lease 0 (`optional_in_flight_writes == 1`).
    let (fr_req, fr_lease) = decode_leases[0];
    let res = router.on_reserve_frontier(
        d_reg.node_id,
        ReserveFrontierWireReq {
            req_id: fr_req,
            lease: fr_lease,
            domain: domain.clone(),
            point: keel_pages::FrontierPoint::Output,
            format: 1,
            tp_layout: keel_pages::TpLayout {
                rank_count: 1,
                layout_tag: 1,
            },
            position: 10,
            epoch: 0,
            preferred_tier: keel_pages::FrontierRouteTier::HostLocal,
            allow_host_pool_fallback: true,
            need_src_state_slot: false,
        },
    );
    assert!(matches!(
        res.outcome,
        ReserveFrontierWireOutcome::Reserved(_)
    ));
    assert_eq!(
        router
            .frontier_metrics()
            .directory
            .optional_in_flight_writes,
        1
    );

    // Quarantine the Decode replica via heartbeat (`healthy: false`) while the node remains connected.
    let outcome = router.apply_heartbeat(&NodeHeartbeatMsg {
        generation: 0,
        group_usage: Vec::new(),
        node_id: d_reg.node_id,
        preprocess: None,
        replicas: vec![ReplicaLoadReport {
            replica_id: d_replica,
            active_seqs: 4,
            queued_tokens: 0,
            active_kv_tokens: 32,
            free_kv_slots: 0,
            tpot_us: 0,
            healthy: false,
            draining: false,
            sched: Default::default(),
            ..Default::default()
        }],
        incarnation: IncarnationId(1),
        transfer_lanes: Default::default(),
    });
    assert_eq!(outcome, HeartbeatOutcome::Accepted);

    let failed_ids: Vec<ReqId> = router
        .take_actions()
        .into_iter()
        .filter_map(|a| match a {
            RouterAction::JobFailed { msg, .. } => {
                assert_eq!(msg.error.code, "replica_quarantined");
                Some(msg.req_id)
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        failed_ids.len(),
        4,
        "all 4 in-flight Decode requests must fail immediately"
    );
    assert_eq!(
        router.active_count(),
        0,
        "active_requests must drop cleanly to 0"
    );
    assert_eq!(router.admin_cluster_status().active_requests, 0);
    assert_eq!(
        router
            .frontier_metrics()
            .directory
            .optional_in_flight_writes,
        0,
        "optional_in_flight_writes must be aborted & fenced cleanly to 0"
    );
    let d_state = router.cluster().replica(d_replica).unwrap();
    assert_eq!(d_state.reserved_seqs, 0);
    assert_eq!(d_state.load.active_seqs, 0);
    assert_eq!(router.cache().pool_handoff_available(d_pool), Some(8));
    // All 4 leases are released so the 8 cached prompt pages on D are unpinned and reclaimable.
    let (cluster, cache) = router.cluster_and_cache_mut();
    let _ = cache.reclaim(
        cluster,
        ReclaimPlan {
            pool: d_pool,
            kind: KindId(0),
            target_free: initial_free,
            max_nodes: 64,
        },
    );
    assert_eq!(
        router.cache().pool_available_min(d_pool).unwrap(),
        initial_free,
        "all Decode workspace leases must be unpinned and reclaimable back to initial_free"
    );
}
