use std::collections::HashMap;
use std::os::fd::AsRawFd;
use std::sync::Arc;
use std::time::{Duration, Instant};

use keel_engine::{
    KvMover, Layouts, RankPlace, RegionCatalog, RegionId as EngineRegionId, RemoteRegionSpec,
    SlotRef as EngineSlotRef,
};
use keel_engine_protocol::{
    Capabilities, Coverage, ExecMode, KindId, KvKindSpec, KvLayout, KvRankSpec, PROTOCOL_VERSION,
    PartSpec, SamplingParams,
};
use keel_pages::{Geometry, Part};
use keel_protocol::{Envelope, Surface};
use keel_router::policy::defaults::default_policy;
use keel_router::wire::{
    FinishLeaseMsg, HandoffOffloadedMsg, HostPoolRegistration, KvLoadedMsg, PrefillDoneMsg,
    ReclaimDoneMsg, RegisterNodeReq, ReplicaRegistration,
};
use keel_router::{
    CacheDomain, CacheTier, HandoffDesc, IngressReturn, NodeId, PageKey, PartWire, PreprocessedJob,
    PromptUsage, ReclaimPlan, RegionExport, RegionId, ReplicaRole, ReqId, Router, RouterAction,
    RouterConfig, SlotCopy, SlotRef, TierId,
};
use keel_transport::{Fabric, FabricConfig, HostOpts, Priority, Region};

const SLOT_BYTES: u64 = 128;

fn test_caps(model_id: &str, max_seqs: u32) -> Capabilities {
    Capabilities {
        scheduling: Default::default(),
        replay: None,
        protocol_version: PROTOCOL_VERSION,
        engine_name: "vllm-slave".into(),
        build_id: "test".into(),
        model_id: model_id.into(),
        cache_compat: format!("{:032x}", 0x55aa_1234u128),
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
                    slot_bytes: SLOT_BYTES,
                    parts: vec![PartSpec {
                        offset: 0,
                        len: SLOT_BYTES,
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
                name: "swa_handoff".into(),
                coverage: Coverage::Handoff,
                ranks: vec![KvRankSpec {
                    rank: 0,
                    gpu_uuid: None,
                    gpu_ordinal: Some(0),
                    numa: Some(0),
                    slot_bytes: SLOT_BYTES,
                    parts: vec![PartSpec {
                        offset: 0,
                        len: SLOT_BYTES,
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
        tenant: b"tenant-cluster".to_vec(),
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

/// Simulated Node Master holding a real `Fabric` (loopback), `Layouts`, `RegionCatalog`, and `KvMover`.
struct SimNode {
    peer_addr: String,
    fabric: Arc<Fabric>,
    layouts: Arc<Layouts>,
    catalog: RegionCatalog,
    mover: KvMover,
    backing: HashMap<RegionId, Region>,
}

impl SimNode {
    fn new(name: &str) -> Self {
        let fabric = Fabric::new(FabricConfig {
            name: name.into(),
            ..FabricConfig::default()
        })
        .expect("fabric");
        let layouts = Arc::new(Layouts::default());
        let catalog = RegionCatalog::new(fabric.clone(), layouts.clone());
        let mover = KvMover::new(fabric.clone(), layouts.clone()).expect("mover");
        Self {
            peer_addr: format!("loopback:{name}"),
            fabric,
            layouts,
            catalog,
            mover,
            backing: HashMap::new(),
        }
    }

    fn alloc_export(&self, kind: KindId, slots: u32) -> (Region, Geometry, RegionExport) {
        let geom = Geometry::single(0, SLOT_BYTES, SLOT_BYTES);
        let reg = self
            .fabric
            .alloc_host(u64::from(slots) * SLOT_BYTES, HostOpts::default())
            .expect("alloc host");
        let desc = self.fabric.export(&reg).expect("export");
        let export = RegionExport {
            mapping_generation: 0,
            incarnation: 1,
            generation: 1,
            region: RegionId(0),
            node: NodeId(0),
            kind,
            rank: 0,
            slots,
            parts: vec![PartWire {
                base: 0,
                stride: SLOT_BYTES,
                len: SLOT_BYTES,
            }],
            sharding: Vec::new(),
            transport_desc: desc.to_bytes(),
        };
        (reg, geom, export)
    }

    fn bind_local(&mut self, rid: RegionId, reg: Region, geom: Geometry) {
        self.layouts.insert(
            EngineRegionId(rid.0),
            vec![RankPlace::local(0, reg.clone(), geom)],
        );
        self.backing.insert(rid, reg);
    }

    fn write_slot(&self, slot: SlotRef, byte: u8) {
        let reg = &self.backing[&slot.region];
        // SAFETY: host region is writable for its allocated length.
        unsafe {
            let buf = std::slice::from_raw_parts_mut(reg.host_ptr().unwrap(), reg.len() as usize);
            let start = (u64::from(slot.index) * SLOT_BYTES) as usize;
            buf[start..start + SLOT_BYTES as usize].fill(byte);
        }
    }

    fn read_slot_byte(&self, slot: SlotRef) -> u8 {
        let reg = &self.backing[&slot.region];
        // SAFETY: host region is readable for its allocated length.
        unsafe {
            let buf = std::slice::from_raw_parts(reg.host_ptr().unwrap(), reg.len() as usize);
            let start = (u64::from(slot.index) * SLOT_BYTES) as usize;
            let first = buf[start];
            assert!(
                buf[start..start + SLOT_BYTES as usize]
                    .iter()
                    .all(|&b| b == first),
                "corrupted slot bytes at {slot:?}"
            );
            first
        }
    }

    fn import_from_cmd(&self, peer_addrs: &[(NodeId, String)], exports: &[RegionExport]) {
        let peers: Vec<(u32, String)> = peer_addrs.iter().map(|(n, a)| (n.0, a.clone())).collect();
        let specs: Vec<RemoteRegionSpec> = exports
            .iter()
            .map(|e| RemoteRegionSpec {
                mapping_generation: 0,
                incarnation: e.incarnation,
                generation: e.generation,
                region: EngineRegionId(e.region.0),
                node_id: e.node.0,
                rank: e.rank,
                parts: e
                    .parts
                    .iter()
                    .map(|p| Part {
                        base: p.base,
                        stride: p.stride,
                        len: p.len,
                    })
                    .collect(),
                sharding: e.sharding.clone(),
                transport_desc: e.transport_desc.clone(),
            })
            .collect();
        self.catalog
            .ensure_imported(&peers, &specs)
            .expect("ensure_imported");
    }

    fn run_copies(&mut self, ticket: u64, copies: &[SlotCopy], prio: Priority) -> bool {
        let map = |r: SlotRef| EngineSlotRef {
            region: EngineRegionId(r.region.0),
            index: r.index,
            span: r.span,
        };
        let pairs: Vec<_> = copies
            .iter()
            .map(|c| keel_engine::LogicalCopy {
                kind: c.kind,
                anchor: c.anchor,
                src: map(c.src),
                dst: map(c.dst),
            })
            .collect();
        let immediate = self
            .mover
            .submit(ticket, &pairs, prio)
            .expect("mover submit");
        if immediate {
            return true;
        }
        let start = Instant::now();
        loop {
            for (tid, ok) in self.mover.poll() {
                if tid == ticket {
                    return ok;
                }
            }
            assert!(start.elapsed() < Duration::from_secs(5), "mover timed out");
            let mut pfd = libc::pollfd {
                fd: self.mover.wait_fd().as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            // SAFETY: pfd points to a live pollfd.
            let _ = unsafe { libc::poll(&mut pfd, 1, 5) };
        }
    }
}

#[test]
fn three_tier_cascading_eviction_with_blocked_wakeup_and_multi_dst_rdma() {
    let mut policy = default_policy();
    policy.prefill.extra_pages = 0;
    policy.cache.low_free_percent = 50;
    policy.cache.target_free_percent = 100;
    let mut router = Router::new(policy, RouterConfig::default());

    let caps = test_caps("test-model", 4);
    let domain = CacheDomain::from_capabilities(&caps);

    let mut n1 = SimNode::new("tier-node-1");
    let mut n2 = SimNode::new("tier-node-2");
    let mut n3 = SimNode::new("tier-node-3");

    // Register Node 2 and Node 3 first, then build a multi-node ClusterCold pool spanning both!
    let n2_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "node-2".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: n2.peer_addr.clone(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                host_pools: Vec::new(),
                frontier_pools: Vec::new(),
                replicas: Vec::new(),
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();
    let n3_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "node-3".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: n3.peer_addr.clone(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                host_pools: Vec::new(),
                frontier_pools: Vec::new(),
                replicas: Vec::new(),
                node_id: None,
                incarnation: keel_router::IncarnationId::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap();

    let (n2_cold_reg, n2_cold_g, n2_cold_exp) = n2.alloc_export(KindId(0), 2);
    let (n3_cold_reg, n3_cold_g, n3_cold_exp) = n3.alloc_export(KindId(0), 2);
    let (_cold_pool, cold_assigned) = router
        .register_pooled_tier(
            CacheTier::HostPool,
            domain.clone(),
            vec![
                (n2_reg.node_id, vec![(KindId(0), 2)], vec![n2_cold_exp]),
                (n3_reg.node_id, vec![(KindId(0), 2)], vec![n3_cold_exp]),
            ],
        )
        .unwrap();
    let n2_cold_rid = cold_assigned
        .iter()
        .find(|(n, _, _)| *n == n2_reg.node_id)
        .unwrap()
        .2;
    let n3_cold_rid = cold_assigned
        .iter()
        .find(|(n, _, _)| *n == n3_reg.node_id)
        .unwrap()
        .2;
    n2.bind_local(n2_cold_rid, n2_cold_reg, n2_cold_g);
    n3.bind_local(n3_cold_rid, n3_cold_reg, n3_cold_g);

    // Node 1: GPU Workspace (4 slots) -> LocalWarm HostPool (4 slots) -> ClusterCold (4 slots across Node 2 & Node 3).
    let (n1_warm_reg, n1_warm_g, n1_warm_exp) = n1.alloc_export(KindId(0), 4);
    let (n1_gpu_kv_reg, n1_gpu_kv_g, n1_gpu_kv_exp) = n1.alloc_export(KindId(0), 4);
    let (n1_gpu_ho_reg, n1_gpu_ho_g, n1_gpu_ho_exp) = n1.alloc_export(KindId(1), 2);

    let n1_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "node-1".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: n1.peer_addr.clone(),
                host_mem_bytes: 64 << 30,
                preprocess: None,
                host_pools: vec![HostPoolRegistration {
                    tier: CacheTier::HostLocal,
                    domain: domain.clone(),
                    slots_per_kind: vec![(KindId(0), 4)],
                    exports: vec![n1_warm_exp],
                    handoff_staging_slots: 0,
                    staging_exports: Vec::new(),
                    scope: keel_router::StorageScope::Local,
                }],
                frontier_pools: Vec::new(),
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
                        exports: vec![n1_gpu_kv_exp, n1_gpu_ho_exp],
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
    let p_replica = n1_reg.replicas[0].replica_id;
    let gpu_pool = n1_reg.replicas[0].workspace().unwrap().workspace_pool;
    let warm_rid = n1_reg.host_pools[0].1[0].1;
    let gpu_kv_rid = n1_reg.replicas[0].workspace().unwrap().workspace_regions[0];
    let gpu_ho_rid = n1_reg.replicas[0].workspace().unwrap().workspace_regions[1];
    n1.bind_local(warm_rid, n1_warm_reg, n1_warm_g);
    n1.bind_local(gpu_kv_rid, n1_gpu_kv_reg, n1_gpu_kv_g);
    n1.bind_local(gpu_ho_rid, n1_gpu_ho_reg, n1_gpu_ho_g);

    // Helper: fill 4 pages on Node 1 GPU, write distinctive bytes, seal, and unpin lease.
    let fill_gpu_4_pages =
        |router: &mut Router<_>, n1: &SimNode, req_id: u64, base_key: u128, tag: u8| {
            let keys: Vec<u128> = (0..4).map(|i| base_key + i).collect();
            let job = make_job(req_id, "fast", vec![1; 16], keys.clone());
            assert!(router.submit_job(job).accepted);
            router.step();
            let cmd = router
                .take_actions()
                .into_iter()
                .find_map(|a| match a {
                    RouterAction::RunPrefill { cmd, .. } => Some(cmd),
                    _ => None,
                })
                .expect("RunPrefill");
            for (i, &slot) in cmd.page_tables[0].1.iter().take(4).enumerate() {
                n1.write_slot(slot, tag + i as u8);
            }
            router.on_prefill_done(PrefillDoneMsg {
                handoff: HandoffDesc {
                    req_id: ReqId(req_id),
                    prefill_node: n1_reg.node_id,
                    prefill_replica: p_replica,
                    prefill_lease: cmd.lease,
                    first_token: 7,
                    first_token_logprob: None,
                    sealed_pages: 4,
                    tail_pages: Vec::new(),
                    state_slots: Vec::new(),
                    prompt_usage: PromptUsage::default(),
                },
                sealed: keys.into_iter().map(|k| (PageKey(k), Vec::new())).collect(),
                error: None,
            });
            router.cancel_job(ReqId(req_id));
            let _ = router.take_actions();
        };

    // Pass 1: Fill GPU with batch A (keys 100..104) and evict GPU -> LocalWarm.
    fill_gpu_4_pages(&mut router, &n1, 1, 100, 0x10);
    router.drive_reclaim_chain(
        ReclaimPlan {
            pool: gpu_pool,
            kind: KindId(0),
            target_free: 4,
            max_nodes: 16,
        },
        0,
    );
    for a in router.take_actions() {
        if let RouterAction::ReclaimMove { node_id, cmd } = a {
            assert_eq!(node_id, n1_reg.node_id, "Source-Push must run on Node 1");
            assert!(
                cmd.region_exports.is_empty(),
                "GPU->LocalWarm is local, no remote exports"
            );
            assert!(n1.run_copies(cmd.ticket.0, &cmd.copies, Priority::Background));
            router.on_reclaim_done(ReclaimDoneMsg {
                ticket: cmd.ticket,
                ok: true,
            });
        }
    }

    // Pass 2: Fill GPU with batch B (keys 200..204). Now GPU=4/4 AND LocalWarm=4/4!
    fill_gpu_4_pages(&mut router, &n1, 2, 200, 0x20);

    // Reclaim GPU -> blocked by LocalWarm! Router must cascade LocalWarm -> ClusterCold (Node 2 & Node 3).
    router.drive_reclaim_chain(
        ReclaimPlan {
            pool: gpu_pool,
            kind: KindId(0),
            target_free: 4,
            max_nodes: 16,
        },
        0,
    );
    let cascade_actions = router.take_actions();
    assert!(!cascade_actions.is_empty());

    let mut pushed_to_n2 = 0usize;
    let mut pushed_to_n3 = 0usize;
    let mut saw_remote_exports = 0usize;
    for a in cascade_actions {
        if let RouterAction::ReclaimMove { node_id, cmd } = a {
            assert_eq!(
                node_id, n1_reg.node_id,
                "LocalWarm->ClusterCold Source-Push runs on Node 1"
            );
            saw_remote_exports += cmd.region_exports.len();
            n1.import_from_cmd(&cmd.peer_addrs, &cmd.region_exports);
            for c in &cmd.copies {
                if c.dst.region == n2_cold_rid {
                    pushed_to_n2 += 1;
                } else if c.dst.region == n3_cold_rid {
                    pushed_to_n3 += 1;
                }
            }
            assert!(n1.run_copies(cmd.ticket.0, &cmd.copies, Priority::Background));
            router.on_reclaim_done(ReclaimDoneMsg {
                ticket: cmd.ticket,
                ok: true,
            });
        }
    }
    assert!(
        saw_remote_exports > 0,
        "expected lazy remote RegionExports for ClusterCold"
    );
    assert!(
        pushed_to_n2 > 0 && pushed_to_n3 > 0,
        "expected LocalWarm pages fanned out across both Node 2 ({pushed_to_n2}) and Node 3 ({pushed_to_n3})"
    );

    // Event-driven blocked_waiters wakeup must have IMMEDIATELY queued GPU -> LocalWarm moves!
    let woken_actions = router.take_actions();
    let mut woken_gpu_to_warm = 0usize;
    for a in woken_actions {
        if let RouterAction::ReclaimMove { node_id, cmd } = a {
            assert_eq!(node_id, n1_reg.node_id);
            for c in &cmd.copies {
                assert_eq!(c.src.region, gpu_kv_rid);
                assert_eq!(c.dst.region, warm_rid);
                woken_gpu_to_warm += 1;
            }
            assert!(n1.run_copies(cmd.ticket.0, &cmd.copies, Priority::Background));
            router.on_reclaim_done(ReclaimDoneMsg {
                ticket: cmd.ticket,
                ok: true,
            });
        }
    }
    assert_eq!(
        woken_gpu_to_warm, 4,
        "blocked_waiters should wake GPU->LocalWarm immediately upon LocalWarm->ClusterCold completion"
    );

    // Verify bytes actually arrived on Node 2 and Node 3 via Loopback RDMA WRITE!
    let mut cold_bytes = Vec::new();
    for idx in 0..2 {
        cold_bytes.push(n2.read_slot_byte(SlotRef {
            span: None,
            region: n2_cold_rid,
            index: idx,
        }));
        cold_bytes.push(n3.read_slot_byte(SlotRef {
            span: None,
            region: n3_cold_rid,
            index: idx,
        }));
    }
    cold_bytes.sort_unstable();
    assert_eq!(cold_bytes, vec![0x10, 0x11, 0x12, 0x13]);

    // Both batch A (in ClusterCold) and batch B (in LocalWarm) remain cached in global Directory!
    assert_eq!(
        router
            .cache()
            .query_prefix(
                &domain,
                &[PageKey(100), PageKey(101), PageKey(102), PageKey(103)],
                &[],
                None
            )
            .usable_pages,
        4
    );
    assert_eq!(
        router
            .cache()
            .query_prefix(
                &domain,
                &[PageKey(200), PageKey(201), PageKey(202), PageKey(203)],
                &[],
                None
            )
            .usable_pages,
        4
    );
}

#[test]
fn decode_saturation_offloads_handoff_to_host_staging_releases_p_lease_and_rdma_pulls() {
    let mut policy = default_policy();
    policy.handoff_lead = keel_router::LeadStepHandoffPolicy::post_prefill();
    policy.prefill.extra_pages = 0;
    // Immediately offload waiting handoffs whenever the Decode tier is saturated.
    policy.decode.offload_wait_threshold = Duration::ZERO;
    let mut router = Router::new(policy, RouterConfig::default());

    let caps_p = test_caps("test-model", 2);
    let caps_d = test_caps("test-model", 1); // Tight Decode capacity: only 1 seq at a time!
    let domain = CacheDomain::from_capabilities(&caps_p);

    let mut node_p = SimNode::new("pd-node-p");
    let mut node_d = SimNode::new("pd-node-d");

    // Node P: GPU workspace (2 EveryPage + 1 Handoff!) + LocalWarm + 2 HostHandoffStaging slots.
    let (p_warm_reg, p_warm_g, p_warm_exp) = node_p.alloc_export(KindId(0), 8);
    let (p_stg_kv_reg, p_stg_kv_g, p_stg_kv_exp) = node_p.alloc_export(KindId(0), 2);
    let (p_stg_ho_reg, p_stg_ho_g, p_stg_ho_exp) = node_p.alloc_export(KindId(1), 2);
    let (p_gpu_kv_reg, p_gpu_kv_g, p_gpu_kv_exp) = node_p.alloc_export(KindId(0), 4);
    let (p_gpu_ho_reg, p_gpu_ho_g, p_gpu_ho_exp) = node_p.alloc_export(KindId(1), 2);

    let p_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "p-node".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: node_p.peer_addr.clone(),
                host_mem_bytes: 128 << 30,
                preprocess: None,
                host_pools: vec![HostPoolRegistration {
                    tier: CacheTier::HostLocal,
                    domain: domain.clone(),
                    slots_per_kind: vec![(KindId(0), 8)],
                    exports: vec![p_warm_exp],
                    handoff_staging_slots: 2,
                    staging_exports: vec![p_stg_kv_exp, p_stg_ho_exp],
                    scope: keel_router::StorageScope::Local,
                }],
                frontier_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Prefill,
                        tier: None,
                        ep_name: "p0".into(),
                        capabilities: caps_p,
                        slots_per_kind: vec![4, 2],
                        exports: vec![p_gpu_kv_exp, p_gpu_ho_exp],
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
    node_p.bind_local(p_reg.host_pools[0].1[0].1, p_warm_reg, p_warm_g);
    node_p.bind_local(
        p_reg.replicas[0].workspace().unwrap().workspace_regions[0],
        p_gpu_kv_reg,
        p_gpu_kv_g,
    );
    node_p.bind_local(
        p_reg.replicas[0].workspace().unwrap().workspace_regions[1],
        p_gpu_ho_reg,
        p_gpu_ho_g,
    );
    let stg_kv_rid = p_reg
        .staging_regions
        .iter()
        .find(|(k, _)| *k == KindId(0))
        .unwrap()
        .1;
    let stg_ho_rid = p_reg
        .staging_regions
        .iter()
        .find(|(k, _)| *k == KindId(1))
        .unwrap()
        .1;
    node_p.bind_local(stg_kv_rid, p_stg_kv_reg, p_stg_kv_g);
    node_p.bind_local(stg_ho_rid, p_stg_ho_reg, p_stg_ho_g);
    assert_eq!(router.cluster().staging_free_slots(p_reg.node_id), 2);

    // Node D: Decode replica in "fast" tier with max_seqs = 1.
    let (d_gpu_kv_reg, d_gpu_kv_g, d_gpu_kv_exp) = node_d.alloc_export(KindId(0), 16);
    let (d_gpu_ho_reg, d_gpu_ho_g, d_gpu_ho_exp) = node_d.alloc_export(KindId(1), 4);
    let d_reg = router
        .register_node(
            RegisterNodeReq {
                proc_name: "d-node".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: node_d.peer_addr.clone(),
                host_mem_bytes: 128 << 30,
                preprocess: None,
                host_pools: Vec::new(),
                frontier_pools: Vec::new(),
                replicas: vec![ReplicaRegistration::Managed(
                    keel_router::wire::ManagedRegistration {
                        base_slots_per_kind: vec![],
                        active_slots_per_kind: vec![],
                        receipt: None,
                        role: ReplicaRole::Decode,
                        tier: Some(TierId::new("fast")),
                        ep_name: "d0".into(),
                        capabilities: caps_d,
                        slots_per_kind: vec![16, 4],
                        exports: vec![d_gpu_kv_exp, d_gpu_ho_exp],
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
    node_d.bind_local(
        d_reg.replicas[0].workspace().unwrap().workspace_regions[0],
        d_gpu_kv_reg,
        d_gpu_kv_g,
    );
    node_d.bind_local(
        d_reg.replicas[0].workspace().unwrap().workspace_regions[1],
        d_gpu_ho_reg,
        d_gpu_ho_g,
    );

    // Submit req 1 and req 2 (each has 1 full page + 2 tail tokens = 6 tokens).
    assert!(
        router
            .submit_job(make_job(1, "fast", vec![1, 2, 3, 4, 5, 6], vec![1001]))
            .accepted
    );
    assert!(
        router
            .submit_job(make_job(2, "fast", vec![7, 8, 9, 10, 11, 12], vec![2002]))
            .accepted
    );
    router.step();
    let prefill_cmds: Vec<_> = router
        .take_actions()
        .into_iter()
        .filter_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } => Some(cmd),
            _ => None,
        })
        .collect();
    assert_eq!(prefill_cmds.len(), 2);

    // Populate bytes on Node P GPU and finish Prefill for both requests.
    for cmd in &prefill_cmds {
        let tag = if cmd.job.req_id == ReqId(1) {
            0xA0
        } else {
            0xB0
        };
        node_p.write_slot(cmd.page_tables[0].1[0], tag + 1); // full page
        node_p.write_slot(cmd.page_tables[0].1[1], tag + 2); // tail page
        node_p.write_slot(cmd.private_slots[0].1, tag + 3); // handoff state

        router.on_prefill_done(PrefillDoneMsg {
            handoff: HandoffDesc {
                req_id: cmd.job.req_id,
                prefill_node: p_reg.node_id,
                prefill_replica: p_replica,
                prefill_lease: cmd.lease,
                first_token: 55,
                first_token_logprob: None,
                sealed_pages: 1,
                tail_pages: vec![(KindId(0), cmd.page_tables[0].1[1])],
                state_slots: vec![cmd.private_slots[0]],
                prompt_usage: PromptUsage::default(),
            },
            sealed: vec![(cmd.job.page_keys[0], Vec::new())],
            error: None,
        });
    }

    // Step: req 1 dispatches to Node D (filling max_seqs=1); req 2 waits and triggers OffloadHandoff!
    router.step();
    let actions = router.take_actions();
    let mut req1_decode_cmd = None;
    let mut req2_offload_cmd = None;
    for a in actions {
        match a {
            RouterAction::StartDecode { cmd, .. } => {
                assert_eq!(cmd.job.req_id, ReqId(1));
                req1_decode_cmd = Some(cmd);
            }
            RouterAction::OffloadHandoff { node_id, cmd } => {
                assert_eq!(node_id, p_reg.node_id);
                assert_eq!(cmd.req_id, ReqId(2));
                req2_offload_cmd = Some(cmd);
            }
            other => panic!("unexpected action {other:?}"),
        }
    }
    let d1 = req1_decode_cmd.expect("req 1 StartDecode");
    let off2 = req2_offload_cmd.expect("req 2 OffloadHandoff");
    assert_eq!(router.cluster().staging_free_slots(p_reg.node_id), 1);

    // Execute OffloadHandoff on Node P via KvMover (Priority::Normal) and report done.
    assert!(node_p.run_copies(off2.ticket.0, &off2.copies, Priority::Normal));
    router.on_handoff_offloaded(HandoffOffloadedMsg {
        req_id: ReqId(2),
        ticket: off2.ticket,
        ok: true,
    });

    // Req 2's p_lease is now released, freeing Node P's Handoff slot!
    // Complete req 1 on Node D (pulling from Node P + finishing lease).
    node_d.import_from_cmd(&d1.peer_addrs, &d1.region_exports);
    assert!(node_d.run_copies(1001, &d1.loads, Priority::Expedited));
    assert!(node_d.run_copies(1002, &d1.handoff_loads, Priority::Expedited));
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

    // Next step: req 2 dispatches to Node D, pulling tail+state from Node P's HostHandoffStaging via RDMA!
    router.step();
    let d2 = router
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::StartDecode { cmd, .. } => Some(cmd),
            _ => None,
        })
        .expect("req 2 StartDecode");
    assert_eq!(d2.job.req_id, ReqId(2));
    assert!(
        d2.handoff_loads.iter().any(|c| c.src.region == stg_kv_rid)
            && d2.handoff_loads.iter().any(|c| c.src.region == stg_ho_rid),
        "expected Decode to pull tail & state from HostHandoffStaging"
    );

    // Node D imports incremental staging exports and executes RDMA READ!
    node_d.import_from_cmd(&d2.peer_addrs, &d2.region_exports);
    assert!(node_d.run_copies(2001, &d2.loads, Priority::Expedited));
    assert!(node_d.run_copies(2002, &d2.handoff_loads, Priority::Expedited));

    // Verify exact byte-for-byte integrity on Node D's GPU regions!
    assert_eq!(node_d.read_slot_byte(d2.page_tables[0].1[0]), 0xB1); // full page
    assert_eq!(node_d.read_slot_byte(d2.page_tables[0].1[1]), 0xB2); // tail page from staging
    assert_eq!(node_d.read_slot_byte(d2.private_slots[0].1), 0xB3); // handoff state from staging

    // Once Node D reports KvLoaded { handoff_pulled: true }, Node P's staging slot is freed!
    router.on_kv_loaded(KvLoadedMsg {
        req_id: ReqId(2),
        ticket: d2.load_ticket,
        handoff: Some(keel_engine_protocol::TransferId(d2.lease.0)),
        ok: true,
        error: None,
    });
    assert_eq!(
        router.cluster().staging_free_slots(p_reg.node_id),
        2,
        "HostHandoffStaging slot must be released upon KvLoaded"
    );

    // Node failure broadcasts RegionFailed and cleans Node D's RegionCatalog.
    router.on_node_down(p_reg.node_id);
    let failed_msg = router
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::RegionFailed { node_id, msg } if node_id == d_reg.node_id => Some(msg),
            _ => None,
        })
        .expect("RegionFailed broadcast to surviving Node D");
    assert_eq!(failed_msg.dead_node, p_reg.node_id);
    assert!(failed_msg.regions.contains(&stg_kv_rid));

    let dead_rids: Vec<EngineRegionId> = failed_msg
        .regions
        .iter()
        .map(|r| EngineRegionId(r.0))
        .collect();
    node_d.catalog.remove_regions(&dead_rids);
    node_d.catalog.remove_peer(failed_msg.dead_node.0);
    assert!(!node_d.catalog.is_imported(EngineRegionId(stg_kv_rid.0)));
    assert!(node_d.layouts.ranks(EngineRegionId(stg_kv_rid.0)).is_none());
}

#[test]
fn replicated_tp4_gpu_with_single_rank_host_l3_staging_and_cold_rebuild() {
    use keel_engine_protocol::{CacheKindSchema, ShardingSpec};
    use keel_router::wire::{ManagedRegistration, ReplicaReattachedReq, ReplicaRecoveryMode};

    let rep_sharding = ShardingSpec {
        replicated: true,
        ..ShardingSpec::default()
    }
    .encode();

    let mk_tp4_caps = || -> Capabilities {
        let mk_ranks = |slot_bytes: u64, lens: &[u64], layout: KvLayout, packing: &str| {
            let mut off = 0u64;
            let parts: Vec<PartSpec> = lens
                .iter()
                .map(|&len| {
                    let p = PartSpec { offset: off, len };
                    off += len;
                    p
                })
                .collect();
            (0..4u32)
                .map(|rank| KvRankSpec {
                    rank,
                    gpu_uuid: None,
                    gpu_ordinal: Some(rank),
                    numa: Some(0),
                    slot_bytes,
                    parts: parts.clone(),
                    part_ids: (0..lens.len()).map(|i| format!("p{i}")).collect(),
                    dtype: "uint8".into(),
                    packing: packing.into(),
                    layout,
                })
                .collect::<Vec<_>>()
        };
        Capabilities {
            scheduling: Default::default(),
            replay: None,
            protocol_version: PROTOCOL_VERSION,
            engine_name: "test-engine".into(),
            build_id: "test".into(),
            model_id: "test-model".into(),
            cache_compat: format!("{:032x}", 0xfeed_beefu128),
            page_tokens: 64,
            vocab_size: 32000,
            max_seqs: 32,
            max_batch_tokens: 4096,
            max_queue_depth: 4,
            modes: vec![ExecMode::Prefill, ExecMode::Decode, ExecMode::Mixed],
            features: Vec::new(),
            kv_kinds: vec![
                KvKindSpec {
                    id: KindId(0),
                    name: "kv0".into(),
                    coverage: Coverage::EveryPage,
                    schema: CacheKindSchema {
                        replicated: true,
                        ..Default::default()
                    },
                    ranks: mk_ranks(1_280, &[256, 256, 256, 512], KvLayout::LayerMajor, "plain"),
                },
                KvKindSpec {
                    id: KindId(1),
                    name: "kv1".into(),
                    coverage: Coverage::EveryPage,
                    schema: CacheKindSchema {
                        replicated: true,
                        ..Default::default()
                    },
                    ranks: mk_ranks(640, &[128, 128, 128, 256], KvLayout::LayerMajor, "plain"),
                },
                KvKindSpec {
                    id: KindId(2),
                    name: "handoff".into(),
                    coverage: Coverage::Handoff,
                    schema: Default::default(),
                    ranks: mk_ranks(4_096, &[4_096], KvLayout::SlotMajor, "plain"),
                },
            ],
            buckets: Vec::new(),
            extensions: serde_json::Value::Null,
        }
    };

    let caps = mk_tp4_caps();
    caps.validate().unwrap();
    let domain = CacheDomain::from_capabilities(&caps);

    let mk_exports =
        |kind: KindId, ranks: &[u32], lens: &[u64], slots: u32, sharding: &[u8], tag: u8| {
            let mut base = 0u64;
            let parts: Vec<PartWire> = lens
                .iter()
                .map(|&len| {
                    let p = PartWire {
                        base,
                        stride: lens.iter().sum(),
                        len,
                    };
                    base += len;
                    p
                })
                .collect();
            ranks
                .iter()
                .map(|&rank| RegionExport {
                    mapping_generation: 0,
                    incarnation: 1,
                    generation: 1,
                    region: RegionId(kind.0 as u32),
                    node: NodeId(0),
                    kind,
                    rank,
                    slots,
                    parts: parts.clone(),
                    sharding: sharding.to_vec(),
                    transport_desc: vec![tag, kind.0 as u8, rank as u8, 1],
                })
                .collect::<Vec<_>>()
        };

    let kv0_lens = [256u64, 256, 256, 512];
    let kv1_lens = [128u64, 128, 128, 256];
    let handoff_lens = [4_096u64];

    // GPU workspace exports: all 4 TP ranks for every kind.
    let mut gpu_exports = Vec::new();
    gpu_exports.extend(mk_exports(
        KindId(0),
        &[0, 1, 2, 3],
        &kv0_lens,
        64,
        &rep_sharding,
        1,
    ));
    gpu_exports.extend(mk_exports(
        KindId(1),
        &[0, 1, 2, 3],
        &kv1_lens,
        64,
        &rep_sharding,
        1,
    ));
    gpu_exports.extend(mk_exports(
        KindId(2),
        &[0, 1, 2, 3],
        &handoff_lens,
        16,
        &[],
        1,
    ));

    // HostLocal persistent exports: 1 deduplicated rank (rank 0) for kv0 & kv1, 4x slots (256).
    let mut host_exports = Vec::new();
    host_exports.extend(mk_exports(
        KindId(0),
        &[0],
        &kv0_lens,
        256,
        &rep_sharding,
        2,
    ));
    host_exports.extend(mk_exports(
        KindId(1),
        &[0],
        &kv1_lens,
        256,
        &rep_sharding,
        2,
    ));

    // Staging exports: 1 deduplicated rank for kv0 & kv1, 4 ranks for handoff.
    let mut staging_exports = Vec::new();
    staging_exports.extend(mk_exports(KindId(0), &[0], &kv0_lens, 4, &rep_sharding, 3));
    staging_exports.extend(mk_exports(KindId(1), &[0], &kv1_lens, 4, &rep_sharding, 3));
    staging_exports.extend(mk_exports(
        KindId(2),
        &[0, 1, 2, 3],
        &handoff_lens,
        4,
        &[],
        3,
    ));

    // L3 Storage exports: 1 deduplicated rank (rank 0) for kv0 & kv1, 4x slots (1024).
    let mut l3_exports = Vec::new();
    l3_exports.extend(mk_exports(
        KindId(0),
        &[0],
        &kv0_lens,
        1024,
        &rep_sharding,
        4,
    ));
    l3_exports.extend(mk_exports(
        KindId(1),
        &[0],
        &kv1_lens,
        1024,
        &rep_sharding,
        4,
    ));

    let mut router = Router::new(default_policy(), RouterConfig::default());
    let reply = router
        .register_node(
            RegisterNodeReq {
                node_id: None,
                incarnation: keel_router::IncarnationId(1),
                assignment_generation: 1,
                proc_name: "node-rep-1".into(),
                control_ep: "ctrl".into(),
                link_addr: None,
                transport_peer_addr: "loopback:node-rep-1".into(),
                host_mem_bytes: 576 << 30,
                preprocess: None,
                host_pools: vec![
                    HostPoolRegistration {
                        tier: CacheTier::HostLocal,
                        domain: domain.clone(),
                        slots_per_kind: vec![(KindId(0), 256), (KindId(1), 256)],
                        exports: host_exports,
                        handoff_staging_slots: 4,
                        staging_exports,
                        scope: keel_router::StorageScope::Local,
                    },
                    HostPoolRegistration {
                        tier: CacheTier::Storage { priority: 0 },
                        domain: domain.clone(),
                        slots_per_kind: vec![(KindId(0), 1024), (KindId(1), 1024)],
                        exports: l3_exports,
                        handoff_staging_slots: 0,
                        staging_exports: vec![],
                        scope: keel_router::StorageScope::Local,
                    },
                ],
                frontier_pools: vec![],
                replicas: vec![ReplicaRegistration::Managed(ManagedRegistration {
                    base_slots_per_kind: vec![],
                    active_slots_per_kind: vec![],
                    role: ReplicaRole::Hybrid,
                    tier: Some(TierId::new("default")),
                    ep_name: "rep0".into(),
                    capabilities: caps.clone(),
                    slots_per_kind: vec![64, 64, 16],
                    exports: gpu_exports,
                    receipt: None,
                })],
            },
            None,
            None,
        )
        .expect("registering 4-rank GPU with 1-rank Host/L3/Staging must succeed");

    let rep_id = reply.replicas[0].replica_id;
    let ws_regions = &reply.replicas[0].workspace().unwrap().workspace_regions;
    let gpu_kv0 = ws_regions[0];
    let gpu_kv1 = ws_regions[1];
    let gpu_handoff = ws_regions[2];
    let host_kv0 = reply.host_pools[0].1[0].1;
    let host_kv1 = reply.host_pools[0].1[1].1;
    let l3_kv0 = reply.host_pools[1].1[0].1;
    let l3_kv1 = reply.host_pools[1].1[1].1;
    let stg_kv0 = reply.staging_regions[0].1;
    let stg_handoff = reply.staging_regions[2].1;

    // Verify all transfer directions are routable between 4-rank GPU and 1-rank Host/L3/Staging!
    assert!(router.cluster().can_transfer(gpu_kv0, host_kv0));
    assert!(router.cluster().can_transfer(host_kv0, gpu_kv0));
    assert!(router.cluster().can_transfer(host_kv0, l3_kv0));
    assert!(router.cluster().can_transfer(l3_kv0, host_kv0));
    assert!(router.cluster().can_transfer(gpu_kv0, l3_kv0));
    assert!(router.cluster().can_transfer(l3_kv0, gpu_kv0));
    assert!(router.cluster().can_transfer(gpu_kv0, stg_kv0));
    assert!(router.cluster().can_transfer(stg_kv0, gpu_kv0));
    assert!(router.cluster().can_transfer(gpu_kv1, host_kv1));
    assert!(router.cluster().can_transfer(host_kv1, l3_kv1));
    assert!(router.cluster().can_transfer(gpu_handoff, stg_handoff));
    assert!(router.cluster().can_transfer(stg_handoff, gpu_handoff));

    // Verify reported capacities match deduplicated 4x Host (256) and L3 (1024) slots.
    assert_eq!(router.cluster().region(host_kv0).unwrap().slots, 256);
    assert_eq!(router.cluster().region(host_kv0).unwrap().exports.len(), 1);
    assert_eq!(router.cluster().region(l3_kv0).unwrap().slots, 1024);
    assert_eq!(router.cluster().region(l3_kv0).unwrap().exports.len(), 1);
    assert_eq!(router.cluster().region(gpu_kv0).unwrap().exports.len(), 4);

    // ColdRebuild: replace 4-rank GPU workspace regions and verify 1-rank Host/L3 reachability
    // persists seamlessly across recovery!
    let mut fresh_gpu_exports = Vec::new();
    fresh_gpu_exports.extend(mk_exports(
        KindId(0),
        &[0, 1, 2, 3],
        &kv0_lens,
        64,
        &rep_sharding,
        9,
    ));
    fresh_gpu_exports.extend(mk_exports(
        KindId(1),
        &[0, 1, 2, 3],
        &kv1_lens,
        64,
        &rep_sharding,
        9,
    ));
    fresh_gpu_exports.extend(mk_exports(
        KindId(2),
        &[0, 1, 2, 3],
        &handoff_lens,
        16,
        &[],
        9,
    ));

    let reattach_reply = router
        .on_replica_reattached(ReplicaReattachedReq {
            base_slots_per_kind: vec![],
            active_slots_per_kind: vec![],
            node_id: reply.node_id,
            incarnation: keel_router::IncarnationId(1),
            assignment_generation: 1,
            replica_id: rep_id,
            replica_epoch: 2,
            mode: ReplicaRecoveryMode::ColdRebuild,
            retired_region_ids: vec![gpu_kv0, gpu_kv1, gpu_handoff],
            capabilities: caps,
            slots_per_kind: vec![64, 64, 16],
            new_region_exports: fresh_gpu_exports,
            receipt: None,
        })
        .expect("ColdRebuild must succeed");
    let new_gpu_kv0 = reattach_reply.new_global_region_ids[0];
    assert_ne!(new_gpu_kv0, gpu_kv0);
    let online = |epoch| keel_router::wire::NodeHeartbeatMsg {
        generation: 1,
        group_usage: vec![],
        node_id: reply.node_id,
        incarnation: keel_router::IncarnationId(1),
        preprocess: None,
        replicas: vec![keel_router::wire::ReplicaLoadReport {
            replica_id: rep_id,
            healthy: true,
            replica_epoch: epoch,
            health_state: keel_router::wire::ReplicaHealthState::Online { epoch },
            ..Default::default()
        }],
        transfer_lanes: Default::default(),
    };
    assert!(!router.cluster().can_transfer(new_gpu_kv0, host_kv0));
    router.apply_heartbeat(&online(2));
    assert!(router.cluster().can_transfer(new_gpu_kv0, host_kv0));
    assert!(router.cluster().can_transfer(host_kv0, new_gpu_kv0));
    assert!(router.cluster().can_transfer(l3_kv0, new_gpu_kv0));

    // HotReattach retains the 4-rank GPU workspace regions and preserves Host/L3 reachability.
    let hot_reply = router
        .on_replica_reattached(ReplicaReattachedReq {
            base_slots_per_kind: vec![],
            active_slots_per_kind: vec![],
            node_id: reply.node_id,
            incarnation: keel_router::IncarnationId(1),
            assignment_generation: 1,
            replica_id: rep_id,
            replica_epoch: 3,
            mode: ReplicaRecoveryMode::HotReattach,
            retired_region_ids: vec![],
            capabilities: mk_tp4_caps(),
            slots_per_kind: vec![64, 64, 16],
            new_region_exports: vec![],
            receipt: None,
        })
        .expect("HotReattach must succeed");
    assert!(hot_reply.new_global_region_ids.is_empty());
    assert!(!router.cluster().can_transfer(new_gpu_kv0, host_kv0));
    router.apply_heartbeat(&online(3));
    assert!(router.cluster().can_transfer(new_gpu_kv0, host_kv0));
    assert!(router.cluster().can_transfer(host_kv0, new_gpu_kv0));

    // Reject a persistent Host/L3 pool that erroneously exports >1 rank for a replicated kind.
    let mut bad_host_exports = Vec::new();
    bad_host_exports.extend(mk_exports(
        KindId(0),
        &[0, 1, 2, 3],
        &kv0_lens,
        64,
        &rep_sharding,
        7,
    ));
    bad_host_exports.extend(mk_exports(KindId(1), &[0], &kv1_lens, 64, &rep_sharding, 7));
    let err = router
        .register_node(
            RegisterNodeReq {
                node_id: None,
                incarnation: keel_router::IncarnationId(1),
                assignment_generation: 1,
                proc_name: "node-bad-rep".into(),
                control_ep: "ctrl".into(),
                link_addr: None,
                transport_peer_addr: "loopback:node-bad-rep".into(),
                host_mem_bytes: 576 << 30,
                preprocess: None,
                host_pools: vec![HostPoolRegistration {
                    tier: CacheTier::HostPool,
                    domain,
                    slots_per_kind: vec![(KindId(0), 64), (KindId(1), 64)],
                    exports: bad_host_exports,
                    handoff_staging_slots: 0,
                    staging_exports: vec![],
                    scope: keel_router::StorageScope::Local,
                }],
                frontier_pools: vec![],
                replicas: vec![],
            },
            None,
            None,
        )
        .expect_err("persistent pool exporting >1 rank for replicated kind must be rejected");
    assert!(
        err.to_string().contains("single canonical rank"),
        "unexpected error: {err}"
    );
}
