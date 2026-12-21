//! Synthetic models share geometry and service names but have independent state.
use keel_engine_mock::MockConfig;
use keel_engine_protocol::SamplingParams;
use keel_protocol::{Envelope, Surface};
use keel_qos::{
    Capacity, GroupConfig, ModelScope, MoveCandidate, QosConfig, QosPolicy, Worker,
    cost::ComputeProfile,
};
use keel_router::wire::{RegisterNodeReq, ReplicaRegistration, SetReplicaRoleCmd};
use keel_router::{
    IngressReturn, PageKey, PreprocessedJob, ReplicaId, ReplicaRole, ReqId, Router, RouterAction,
    RouterConfig, TierId,
};

fn job(model: &str, id: u64) -> PreprocessedJob {
    PreprocessedJob {
        trace_id: 0,
        tokenizer_id: None,
        usage_keys: Vec::new(),
        usage_seed: None,
        shared_page_keys: false,
        cache_domain: None,
        req_id: ReqId(id),
        model_id: model.into(),
        tier: TierId::new("fast"),
        priority: 0,
        tenant: vec![],
        billing: Default::default(),
        tokens: vec![42; 1024],
        page_keys: (0..16).map(PageKey).collect(),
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
            proc_name: "gw".into(),
            ep_id: 1,
            link_addr: None,
        },
    }
}

type TestRouter = Router<QosPolicy>;

fn add(r: &mut TestRouter, model: &str, name: &str, role: ReplicaRole, tier: &str) -> ReplicaId {
    add_with(r, model, name, role, tier, |_| {})
}

fn add_with(
    r: &mut TestRouter,
    model: &str,
    name: &str,
    role: ReplicaRole,
    tier: &str,
    configure: impl FnOnce(&mut keel_engine_protocol::Capabilities),
) -> ReplicaId {
    add_sized(r, model, name, role, tier, 128, configure)
}

fn add_sized(
    r: &mut TestRouter,
    model: &str,
    name: &str,
    role: ReplicaRole,
    tier: &str,
    capacity: u32,
    configure: impl FnOnce(&mut keel_engine_protocol::Capabilities),
) -> ReplicaId {
    let node = format!("{model}-{name}");
    let mut caps = MockConfig {
        model_id: model.into(),
        page_tokens: 64,
        max_seqs: 8,
        has_boundary: false,
        has_handoff: true,
        ..Default::default()
    }
    .capabilities();
    configure(&mut caps);
    let slots = vec![capacity; caps.kv_kinds.len()];
    r.register_node(
        RegisterNodeReq {
            proc_name: node.clone(),
            control_ep: "ctrl".into(),
            link_addr: None,
            transport_peer_addr: format!("loopback:{node}"),
            host_mem_bytes: 0,
            preprocess: None,
            host_pools: vec![],
            frontier_pools: Vec::new(),
            replicas: vec![ReplicaRegistration::Managed(
                keel_router::wire::ManagedRegistration {
                    base_slots_per_kind: vec![],
                    active_slots_per_kind: vec![],
                    receipt: None,
                    role,
                    tier: role.can_decode().then(|| TierId::new(tier)),
                    ep_name: "rep".into(),
                    capabilities: caps,
                    slots_per_kind: slots,
                    exports: vec![],
                },
            )],
            node_id: None,
            incarnation: Default::default(),
            assignment_generation: 0,
        },
        None,
        None,
    )
    .unwrap()
    .replicas[0]
        .replica_id
}

fn config() -> QosConfig {
    QosConfig {
        groups: vec![
            GroupConfig {
                tier: "fast".into(),
                priority: 10,
                decode: keel_qos::DecodeConfig {
                    preempt_batch: 1,
                    ..Default::default()
                },
                borrowing: keel_qos::BorrowingConfig {
                    queue_on_failover: true,
                    ..Default::default()
                },
                ..Default::default()
            },
            GroupConfig {
                tier: "bulk".into(),
                priority: 1,
                borrowing: keel_qos::BorrowingConfig {
                    min_replicas: 0,
                    ..Default::default()
                },
                ..Default::default()
            },
        ],
        rebalance: keel_qos::RebalanceConfig {
            enabled: true,
            pd_balance: false,
            sustain_ms: 0,
            cooldown_ms: 60_000,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn moves(r: &mut TestRouter) -> Vec<SetReplicaRoleCmd> {
    r.step();
    r.take_actions()
        .into_iter()
        .filter_map(|a| match a {
            RouterAction::SetReplicaRole(cmd) => Some(cmd),
            _ => None,
        })
        .collect()
}

fn incremental_router() -> TestRouter {
    let mut cfg = config();
    cfg.max_active_prefills = Some(8);
    cfg.groups[0].decode.preempt_batch = 8;
    QosPolicy::default()
        .with_qos(cfg)
        .unwrap()
        .with_placement_score(|candidate| u64::from(candidate.replica.0))
        .into_router(
            ModelScope::All,
            RouterConfig {
                incremental_prefill_min_pages: 8,
                ..Default::default()
            },
        )
        .unwrap()
}

fn prompt(id: u64, pages: u32) -> PreprocessedJob {
    let mut req = job("model", id);
    req.tokens = vec![42; pages as usize * 64];
    req.page_keys = (0..pages)
        .map(|i| PageKey(u128::from(id) * 100 + u128::from(i)))
        .collect();
    req
}

fn dispatch(router: &mut TestRouter) -> Vec<keel_router::wire::RunPrefillCmd> {
    router.step();
    router
        .take_actions()
        .into_iter()
        .filter_map(|action| match action {
            RouterAction::RunPrefill { cmd, .. } => Some(cmd),
            _ => None,
        })
        .collect()
}

#[test]
fn an_exhausted_handoff_kind_cannot_capture_prefill_placement() {
    let mut r = incremental_router();
    let first = add(&mut r, "model", "a", ReplicaRole::Prefill, "");
    let peer = add(&mut r, "model", "b", ReplicaRole::Prefill, "");
    add(&mut r, "model", "d", ReplicaRole::Decode, "fast");
    let (cluster, cache) = r.cluster_and_cache_mut();
    let rep = cluster.replica(first).unwrap();
    let kind = rep
        .domain
        .kinds_with(keel_engine_protocol::Coverage::Handoff)
        .next()
        .unwrap();
    let held = cache
        .admit(
            cluster,
            &keel_router::AdmitParams {
                domain: &rep.domain,
                workspace: rep.workspace_pool,
                dst_node: rep.node_id,
                keys: &[],
                max_use_pages: 0,
                need_boundary: &[],
                total_pages: 1,
                private_slots: &[(kind, 128)],
                snapshots: None,
                accounted_pages: 0,
            },
            |_, _| None,
        )
        .unwrap();
    assert_eq!(cache.pool_handoff_available(rep.workspace_pool), Some(0));
    assert!(r.submit_job(prompt(1, 4)).accepted);
    assert_eq!(dispatch(&mut r)[0].replica_id, peer);
    r.cache_mut().release(held.lease).unwrap();
    assert!(r.submit_job(prompt(2, 4)).accepted);
    assert_eq!(dispatch(&mut r)[0].replica_id, first);
}

#[test]
fn losing_the_large_decoder_keeps_the_small_handoff_window_open() {
    let mut cfg = config();
    cfg.groups[0].decode.handoff_backlog_per_replica = 0;
    let mut r = QosPolicy::default()
        .with_qos(cfg)
        .unwrap()
        .into_router("model", Default::default())
        .unwrap();
    add(&mut r, "model", "p", ReplicaRole::Prefill, "");
    let large = add(&mut r, "model", "large", ReplicaRole::Decode, "fast");
    add_sized(
        &mut r,
        "model",
        "small",
        ReplicaRole::Decode,
        "fast",
        8,
        |_| {},
    );
    assert!(r.submit_job(prompt(1, 16)).accepted);
    let first = dispatch(&mut r).remove(0);
    r.cluster_mut().replica_mut(large).unwrap().admin_draining = true;
    assert!(r.submit_job(prompt(2, 4)).accepted);
    let second = dispatch(&mut r).remove(0);
    assert_eq!(second.job.req_id, ReqId(2));
    r.on_prefill_done(keel_router::wire::PrefillDoneMsg {
        handoff: keel_router::HandoffDesc {
            req_id: first.job.req_id,
            prefill_node: r.cluster().replica(first.replica_id).unwrap().node_id,
            prefill_replica: first.replica_id,
            prefill_lease: first.lease,
            first_token: 1,
            first_token_logprob: None,
            sealed_pages: 0,
            tail_pages: vec![],
            state_slots: first.private_slots,
            prompt_usage: Default::default(),
        },
        sealed: vec![],
        error: None,
    });
    assert!(r.submit_job(prompt(3, 4)).accepted);
    assert!(dispatch(&mut r).is_empty());
    assert_eq!(r.decode_queue_len(), 1);
    r.cancel_job(ReqId(2));
    r.on_finish_lease(keel_router::wire::FinishLeaseMsg {
        req_id: ReqId(2),
        lease: second.lease,
        outputs: 0,
        output_keys: vec![],
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    assert_eq!(dispatch(&mut r)[0].job.req_id, ReqId(3));
}

#[test]
fn placement_skips_growth_debt_before_dispatch_and_within_one_sweep() {
    for simultaneous in [false, true] {
        let mut r = incremental_router();
        let p = add_sized(&mut r, "model", "p", ReplicaRole::Prefill, "", 32, |c| {
            c.max_batch_tokens = 256
        });
        let q = add_sized(&mut r, "model", "q", ReplicaRole::Prefill, "", 32, |c| {
            c.max_batch_tokens = 256
        });
        add(&mut r, "model", "d", ReplicaRole::Decode, "fast");
        assert!(r.submit_job(prompt(1, 20)).accepted);
        let mut launches = Vec::new();
        if !simultaneous {
            launches.extend(dispatch(&mut r));
        }
        assert!(r.submit_job(prompt(2, 20)).accepted);
        launches.extend(dispatch(&mut r));
        assert_eq!(
            launches.iter().map(|c| c.replica_id).collect::<Vec<_>>(),
            [p, q]
        );
        assert!(launches.iter().all(|c| c.page_tables[0].1.len() == 6));
        assert_eq!(r.prefill_queue_len(), 0);
    }
}

fn seed_workspace(r: &mut TestRouter, p: ReplicaId, keys: &[PageKey]) {
    let (cluster, cache) = r.cluster_and_cache_mut();
    let rep = cluster.replica(p).unwrap();
    let seed = cache
        .admit(
            cluster,
            &keel_router::AdmitParams {
                domain: &rep.domain,
                workspace: rep.workspace_pool,
                dst_node: rep.node_id,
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
        .unwrap();
    for &key in keys {
        cache.seal(seed.lease, key, &[]).unwrap();
    }
    cache.release(seed.lease).unwrap();
}

#[test]
fn projected_shortage_reclaims_idle_cache_before_retry() {
    let mut r = incremental_router();
    let p = add_sized(&mut r, "model", "p", ReplicaRole::Prefill, "", 32, |c| {
        c.max_batch_tokens = 256
    });
    add(&mut r, "model", "d", ReplicaRole::Decode, "fast");
    seed_workspace(&mut r, p, &(0..32).map(PageKey).collect::<Vec<_>>());
    assert!(r.submit_job(prompt(1, 20)).accepted);
    r.step();
    assert_eq!(dispatch(&mut r)[0].replica_id, p);
}

#[test]
fn parallel_warm_prefixes_preserve_qos_placement_with_separate_decoders() {
    let run = |query_threads| {
        let mut r = Router::new(
            QosPolicy::default(),
            RouterConfig {
                query_threads,
                ..Default::default()
            },
        );
        let p = add(&mut r, "model", "p", ReplicaRole::Prefill, "");
        add(&mut r, "model", "d", ReplicaRole::Decode, "fast");
        let keys: Vec<_> = (0..4).map(PageKey).collect();
        seed_workspace(&mut r, p, &keys);
        for id in 1..=8 {
            let mut req = prompt(id, 6);
            let depth = (id as usize % 4) + 1;
            req.page_keys[..depth].copy_from_slice(&keys[..depth]);
            assert!(r.submit_job(req).accepted);
        }
        let mut result = Vec::new();
        for cmd in dispatch(&mut r) {
            assert_eq!(cmd.matched_pages, (cmd.job.req_id.0 % 4) as u32 + 1);
            result.push((cmd.job.req_id, cmd.replica_id, cmd.matched_pages));
        }
        assert!(!result.is_empty());
        result
    };
    assert_eq!(run(0), run(4));
}

#[test]
fn shared_prefix_counts_once_across_incremental_leases() {
    let mut r = incremental_router();
    let p = add_sized(&mut r, "model", "p", ReplicaRole::Prefill, "", 32, |c| {
        c.max_batch_tokens = 256
    });
    add(&mut r, "model", "d", ReplicaRole::Decode, "fast");
    let keys: Vec<_> = (0..8).map(PageKey).collect();
    seed_workspace(&mut r, p, &keys);
    for id in 1..=3 {
        let mut req = prompt(id, 16);
        req.page_keys[..8].copy_from_slice(&keys);
        assert!(r.submit_job(req).accepted);
        let launches = dispatch(&mut r);
        assert_eq!(launches.len(), 1);
        assert_eq!(launches[0].matched_pages, 8);
        assert_eq!(launches[0].page_tables[0].1.len(), 14);
    }
    let (cluster, cache) = r.cluster_and_cache_mut();
    let rep = cluster.replica(p).unwrap();
    assert_eq!(cache.pool_available_min(rep.workspace_pool), Some(6));
    assert_eq!(cache.prefill_growth_debt(rep), 6);
}

#[test]
fn cold_aged_prompt_reserves_draining_workspace_across_tiers() {
    let mut r = incremental_router();
    let p = add_sized(&mut r, "model", "p", ReplicaRole::Prefill, "", 32, |c| {
        c.max_batch_tokens = 256
    });
    add(&mut r, "model", "d", ReplicaRole::Decode, "fast");
    add(&mut r, "model", "bulk", ReplicaRole::Decode, "bulk");
    assert!(r.submit_job(prompt(1, 20)).accepted);
    let lease = dispatch(&mut r)[0].lease;
    assert!(r.submit_job(prompt(2, 30)).accepted);
    assert!(dispatch(&mut r).is_empty());
    std::thread::sleep(std::time::Duration::from_millis(510));
    let mut young = prompt(3, 4);
    young.tier = TierId::new("bulk");
    assert!(r.submit_job(young).accepted);
    assert!(dispatch(&mut r).is_empty());
    r.cancel_job(ReqId(1));
    r.on_finish_lease(keel_router::wire::FinishLeaseMsg {
        req_id: ReqId(1),
        lease,
        outputs: 0,
        output_keys: vec![],
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    let launches = dispatch(&mut r);
    assert_eq!(launches.len(), 1);
    assert_eq!(
        (launches[0].job.req_id, launches[0].replica_id),
        (ReqId(2), p)
    );
}

#[test]
fn aged_remote_prefix_can_collect_released_pages_before_younger_admissions() {
    let mut cfg = config();
    cfg.max_admitted_kv_pages = Some(32);
    cfg.groups[0].decode.preempt_batch = 8;
    let mut router = QosPolicy::default()
        .with_qos(cfg)
        .unwrap()
        .into_router(ModelScope::All, Default::default())
        .unwrap();
    let p = add(&mut router, "model", "p", ReplicaRole::Prefill, "");
    let d = add(&mut router, "model", "d", ReplicaRole::Decode, "fast");
    let keys: Vec<_> = (100..124).map(PageKey).collect();
    let (cluster, cache) = router.cluster_and_cache_mut();
    let rep = cluster.replica(d).unwrap();
    let seed = cache
        .admit(
            cluster,
            &keel_router::AdmitParams {
                domain: &rep.domain,
                workspace: rep.workspace_pool,
                dst_node: rep.node_id,
                keys: &keys,
                max_use_pages: 0,
                need_boundary: &[],
                total_pages: 24,
                private_slots: &[],
                snapshots: None,
                accounted_pages: 0,
            },
            |_, _| None,
        )
        .unwrap();
    for &key in &keys {
        cache.seal(seed.lease, key, &[]).unwrap();
    }
    cache.release(seed.lease).unwrap();
    assert!(router.submit_job(job("model", 1)).accepted);
    router.step();
    let lease = router
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } => Some(cmd.lease),
            _ => None,
        })
        .unwrap();
    assert_eq!(router.resources()[&p].active_prefill_pages, 16);
    let mut cached = job("model", 2);
    cached.tokens = vec![42; 25 * 64];
    cached.page_keys = keys;
    cached.page_keys.push(PageKey(124));
    assert!(router.submit_job(cached).accepted);
    std::thread::sleep(std::time::Duration::from_millis(1010));
    let mut young = job("model", 3);
    young.page_keys = (200..216).map(PageKey).collect();
    assert!(router.submit_job(young).accepted);
    for _ in 0..3 {
        router.step();
        assert_eq!(router.prefill_queue_len(), 2);
    }
    router.cancel_job(ReqId(1));
    router.on_finish_lease(keel_router::wire::FinishLeaseMsg {
        req_id: ReqId(1),
        lease,
        outputs: 0,
        output_keys: vec![],
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    router.step();
    assert_eq!(router.resources()[&p].active_prefill_pages, 25);
    assert_eq!(router.prefill_queue_len(), 1);
}

#[test]
fn resident_64k_prefix_charges_four_pages_per_turn_and_returns_them_once() {
    let mut cfg = config();
    cfg.max_active_prefills = Some(128);
    cfg.max_admitted_kv_pages = Some(256);
    cfg.groups[0].running.max_pages = Some(256);
    cfg.groups[0].decode.preempt_batch = 128;
    cfg.selection.prefill_batch = 128;
    let mut router = QosPolicy::default()
        .with_qos(cfg)
        .unwrap()
        .into_router(ModelScope::All, Default::default())
        .unwrap();
    let p = add_sized(
        &mut router,
        "model",
        "p",
        ReplicaRole::Prefill,
        "",
        4096,
        |c| c.max_seqs = 128,
    );
    add_sized(
        &mut router,
        "model",
        "d",
        ReplicaRole::Decode,
        "fast",
        4096,
        |c| c.max_seqs = 128,
    );
    let keys: Vec<_> = (1..=1024).map(PageKey).collect();
    let (cluster, cache) = router.cluster_and_cache_mut();
    let rep = cluster.replica(p).unwrap();
    let seed = cache
        .admit(
            cluster,
            &keel_router::AdmitParams {
                domain: &rep.domain,
                workspace: rep.workspace_pool,
                dst_node: rep.node_id,
                keys: &keys,
                max_use_pages: 0,
                need_boundary: &[],
                total_pages: 1024,
                private_slots: &[],
                snapshots: None,
                accounted_pages: 0,
            },
            |_, _| None,
        )
        .unwrap();
    for &key in &keys {
        cache.seal(seed.lease, key, &[]).unwrap();
    }
    cache.release(seed.lease).unwrap();
    for id in 1..=65 {
        let mut req = job("model", id);
        req.tokens = vec![42; 1028 * 64];
        req.page_keys = keys.clone();
        req.page_keys
            .extend((0..4).map(|i| PageKey(2000 + u128::from(id) * 4 + i)));
        let reply = router.submit_job(req);
        assert!(reply.accepted, "{:?}", reply.reject_error);
    }
    let mut launches = Vec::new();
    for _ in 0..65 {
        router.step();
        let before = launches.len();
        for action in router.take_actions() {
            if let RouterAction::RunPrefill { cmd, .. } = action {
                assert_eq!(cmd.matched_pages, 1024);
                launches.push((cmd.job.req_id, cmd.lease));
            }
        }
        if launches.len() == before {
            break;
        }
    }
    assert_eq!(launches.len(), 64);
    assert_eq!(router.resources()[&p].active_prefill_pages, 256);
    assert_eq!(router.resources()[&p].active_by_group[&1].pages, 256);
    assert_eq!(router.prefill_queue_len(), 1);
    for (id, lease) in launches {
        router.cancel_job(id);
        router.on_finish_lease(keel_router::wire::FinishLeaseMsg {
            req_id: id,
            lease,
            outputs: 0,
            output_keys: vec![],
            error: None,
            physical_depth: 0,
            confirmed_tokens: 0,
        });
    }
    let res = &router.resources()[&p];
    assert_eq!((res.active_prefills, res.active_prefill_pages), (0, 0));
    assert!(res.active_by_group.is_empty());
}

#[test]
fn uneven_pool_rotation_charges_the_selected_tier_in_its_own_pool() {
    use keel_router::{PrefillPolicy, PrefillSchedView, QueuedPrefillView};

    let mut r = QosPolicy::default()
        .with_qos(config())
        .unwrap()
        .into_router(ModelScope::All, Default::default())
        .unwrap();
    let ids =
        ["alpha", "beta", "gamma"].map(|model| add(&mut r, model, "p", ReplicaRole::Prefill, ""));
    let replicas = ids.map(|id| r.cluster().replica(id).unwrap());
    let fast = TierId::new("fast");
    let bulk = TierId::new("bulk");
    let queued = [
        (0, &fast),
        (0, &fast),
        (0, &bulk),
        (1, &fast),
        (2, &fast),
        (2, &fast),
        (2, &bulk),
    ]
    .into_iter()
    .enumerate()
    .map(|(id, (i, tier))| QueuedPrefillView {
        req_id: ReqId(id as u64),
        tier,
        model_id: replicas[i].model_id(),
        domain: Some(&replicas[i].domain),
        placed: None,
        priority: 0,
        prompt_tokens: 16,
        page_count: 1,
        has_media: false,
        prefix_hit: Default::default(),
        wait_time: std::time::Duration::ZERO,
        policy_meta: &[],
    })
    .collect::<Vec<_>>();
    let view = PrefillSchedView {
        queued: &queued,
        replicas: &replicas,
        decode_tiers: &[],
    };
    let mut policy = r.policy().clone();
    // Beta runs out after one turn. Alpha and gamma each owe their next
    // turn to bulk, even when the next pool has a different service history.
    for expected in [
        [0, 3, 4, 2, 6, 1, 5],
        [3, 4, 0, 6, 2, 5, 1],
        [4, 0, 3, 6, 2, 5, 1],
    ] {
        let scheduled = policy.schedule_prefill(&view);
        let requests: Vec<_> = scheduled.iter().map(|d| d.req_id.0).collect();
        assert_eq!(requests, expected);
    }
}

#[test]
fn independent_models_keep_their_own_cooldown_and_donors() {
    let mut router = QosPolicy::default()
        .with_qos(config())
        .unwrap()
        .into_router(ModelScope::All, Default::default())
        .unwrap();
    let donors = ["alpha", "beta"].map(|name| {
        add(&mut router, name, "hybrid", ReplicaRole::Hybrid, "fast");
        add(&mut router, name, "decode", ReplicaRole::Decode, "bulk")
    });
    for (id, name) in [(1, "alpha"), (2, "beta")] {
        assert!(router.submit_job(job(name, id)).accepted);
    }
    assert!(moves(&mut router).is_empty());
    for (id, name, donor) in [(3, "alpha", donors[0]), (4, "beta", donors[1])] {
        assert!(router.submit_job(job(name, id)).accepted);
        let applied = moves(&mut router);
        assert_eq!(applied.len(), 1);
        assert_eq!(applied[0].replica_id, donor);
        router.on_replica_role_applied(&applied[0]);
    }
}

#[test]
fn model_scope_filters_discovery_and_rejects_jobs_even_without_route_checks() {
    let mut router = QosPolicy::default()
        .with_qos(config())
        .unwrap()
        .with_capacity_model(|w: &Worker, _: &GroupConfig, _: ComputeProfile| {
            let normal = if w.model_id == "alpha" { 2 } else { 5 };
            Capacity {
                normal,
                peak: normal,
            }
        })
        .into_router(
            ModelScope::Selected(["alpha".into(), "beta".into()].into()),
            Default::default(),
        )
        .unwrap();
    let [a, b, _] = ["alpha", "beta", "gamma"]
        .map(|name| add(&mut router, name, "h", ReplicaRole::Hybrid, "fast"));
    router.step();
    assert_eq!(router.resources()[&a].limits.decode, Some(2));
    assert_eq!(router.resources()[&b].limits.decode, Some(5));
    let info = router.cluster_info();
    assert_eq!(info.healthy_prefill_replicas, 2);
    assert_eq!(info.routes.len(), 2);
    assert!(info.routes.iter().all(|r| r.0 != "gamma"));
    let rejected = router.submit_job(job("gamma", 1));
    assert!(!rejected.accepted);
    assert_eq!(rejected.reject_error.unwrap().code, "unknown_model");
    assert_eq!(router.prefill_queue_len(), 0);
    assert!(
        QosPolicy::default()
            .into_router(ModelScope::Selected(Default::default()), Default::default())
            .is_err()
    );
}

#[test]
fn vetoed_standby_does_not_advertise_a_route_or_admit_failover() {
    let mut router = QosPolicy::default()
        .with_qos(config())
        .unwrap()
        .with_rebalance_policy(|c: MoveCandidate<'_>| (c.worker.model_id == "alpha").then_some(0))
        .into_router(
            ModelScope::All,
            RouterConfig {
                reject_when_no_healthy_replicas: true,
                ..Default::default()
            },
        )
        .unwrap();
    for model in ["alpha", "beta"] {
        add(&mut router, model, "p", ReplicaRole::Prefill, "");
        add(&mut router, model, "d", ReplicaRole::Decode, "bulk");
    }
    let info = router.cluster_info();
    let serves_fast = |name: &str| {
        info.routes
            .iter()
            .any(|r| r.0 == name && r.1.as_str() == "fast")
    };
    assert!(serves_fast("alpha"));
    assert!(!serves_fast("beta"));
    assert!(!router.submit_job(job("beta", 2)).accepted);
    assert!(router.submit_job(job("alpha", 1)).accepted);
    let applied = moves(&mut router);
    assert_eq!(applied.len(), 1);
    assert_eq!(
        router
            .cluster()
            .replica(applied[0].replica_id)
            .unwrap()
            .model_id(),
        "alpha"
    );
}

#[test]
fn vetoed_recalls_are_excluded_from_readiness_after_a_loan() {
    let mut router = QosPolicy::default()
        .with_qos(config())
        .unwrap()
        .with_rebalance_policy(|c: MoveCandidate<'_>| (!c.returning_home()).then_some(0))
        .into_router(
            "alpha",
            RouterConfig {
                reject_when_no_healthy_replicas: true,
                ..Default::default()
            },
        )
        .unwrap();
    add(&mut router, "alpha", "p", ReplicaRole::Prefill, "");
    add(&mut router, "alpha", "d", ReplicaRole::Decode, "bulk");
    assert!(router.submit_job(job("alpha", 1)).accepted);
    let applied = moves(&mut router);
    assert_eq!(applied.len(), 1);
    router.on_replica_role_applied(&applied[0]);
    let info = router.cluster_info();
    assert!(info.routes.iter().all(|r| r.1.as_str() != "bulk"));
    let mut j = job("alpha", 2);
    j.tier = TierId::new("bulk");
    assert!(!router.submit_job(j).accepted);
}

fn asymmetric_prefills(queue_batch: Option<u32>) -> (TestRouter, ReplicaId) {
    let mut cfg = config();
    cfg.groups[0].decode.handoff_backlog_per_replica = 0;
    cfg.groups[0].decode.queue_batch = queue_batch;
    let mut router = QosPolicy::default()
        .with_qos(cfg)
        .unwrap()
        .into_router(
            "alpha",
            RouterConfig {
                reject_when_no_healthy_replicas: true,
                ..Default::default()
            },
        )
        .unwrap();
    for name in ["a", "b"] {
        add_with(
            &mut router,
            "alpha",
            name,
            ReplicaRole::Prefill,
            "",
            |caps| {
                caps.kv_kinds[0].schema = serde_json::from_value(serde_json::json!({
                    "layout": name,
                    "routes": [{"from": name, "to": "d", "planner": "pack"}]
                }))
                .unwrap();
            },
        );
    }
    let decoder = add_with(
        &mut router,
        "alpha",
        "d",
        ReplicaRole::Decode,
        "fast",
        |caps| {
            caps.max_seqs = 3;
            caps.kv_kinds[0].schema = serde_json::from_value(serde_json::json!({
                "layout": "d",
                "routes": [
                    {"from": "a", "to": "d", "planner": "pack"},
                    {"from": "b", "to": "d", "planner": "pack"}
                ]
            }))
            .unwrap();
        },
    );
    (router, decoder)
}

#[test]
fn draining_producer_keeps_its_unbound_downstream_charge() {
    let (mut router, _) = asymmetric_prefills(None);
    assert!(router.submit_job(job("alpha", 1)).accepted);
    router.step();
    let producer = router
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } => Some(cmd.replica_id),
            _ => None,
        })
        .unwrap();
    router
        .cluster_mut()
        .replica_mut(producer)
        .unwrap()
        .admin_draining = true;
    assert!(router.submit_job(job("alpha", 2)).accepted);
    router.step();
    assert_eq!(router.prefill_queue_len(), 1);
}

#[test]
fn asymmetric_prefills_share_one_decoder_budget_without_inventing_a_reverse_route() {
    let (mut router, decoder) = asymmetric_prefills(Some(3));
    for id in [1, 2] {
        assert!(router.submit_job(job("alpha", id)).accepted);
    }
    router.step();
    let n = router
        .take_actions()
        .iter()
        .filter(|a| matches!(a, RouterAction::RunPrefill { .. }))
        .count();
    assert_eq!(n, 1);
    assert_eq!(router.prefill_queue_len(), 1);
    // The first unbound Prefill occupies the normal seat. The pending
    // prompt can now trigger exactly one additional seat at the shared
    // destination, even though its producer belongs to another pool.
    add_with(
        &mut router,
        "other",
        "tick",
        ReplicaRole::Hybrid,
        "bulk",
        |caps| caps.cache_compat = format!("{:032x}", 0xbb),
    );
    router.step();
    assert_eq!(router.resources()[&decoder].limits.decode, Some(2));
    assert_eq!(router.prefill_queue_len(), 0);
}

#[test]
fn pending_pd_reserves_capacity_without_stalling_other_tier_loans() {
    use keel_router::wire::{AdminReplicaResourceReq, AdminReplicaRoleReq};
    let mut cfg = config();
    cfg.groups[1].borrowing.min_replicas = 1;
    cfg.groups[0].borrowing.preempt_order = vec!["bulk:1".into()];
    let mut r = QosPolicy::default()
        .with_qos(cfg)
        .unwrap()
        .into_router("alpha", Default::default())
        .unwrap();
    add(&mut r, "alpha", "p", ReplicaRole::Prefill, "");
    let [first, second, third] =
        ["z", "b", "a"].map(|name| add(&mut r, "alpha", name, ReplicaRole::Decode, "bulk"));
    let to_p = |replica_id| AdminReplicaRoleReq {
        replica_id,
        expected_generation: 0,
        role: ReplicaRole::Prefill,
        tier: None,
        restart: false,
    };
    assert_eq!(r.resources()[&second].tier_slot, Some(1));
    assert!(r.handle_admin_replica_role(to_p(first)).ok);
    r.update_replica_resource(AdminReplicaResourceReq {
        replica_id: second,
        role_locked: Some(true),
        ..Default::default()
    })
    .unwrap();
    assert!(r.submit_job(job("alpha", 1)).accepted);
    let pending = moves(&mut r);
    let pd = pending.iter().find(|cmd| cmd.replica_id == first).unwrap();
    let loan = pending.iter().find(|cmd| cmd.replica_id == second).unwrap();
    assert_eq!(loan.tier, Some(TierId::new("fast")));
    assert!(!r.handle_admin_replica_role(to_p(third)).ok);
    assert!(
        r.update_replica_resource(AdminReplicaResourceReq {
            replica_id: second,
            adopt_current: true,
            ..Default::default()
        })
        .is_err()
    );
    r.on_replica_role_applied(loan);
    r.on_replica_role_applied(pd);
    r.on_replica_role_applied(loan);
    assert_eq!(r.resources()[&second].applied_role_changes, 1);
    assert_eq!(r.resources()[&second].base_tier, Some(TierId::new("bulk")));
    r.update_replica_resource(AdminReplicaResourceReq {
        replica_id: second,
        expected_generation: 1,
        adopt_current: true,
        locked: Some(false),
        role_locked: Some(true),
        ..Default::default()
    })
    .unwrap();
    let resource = &r.resources()[&second];
    assert_eq!(resource.home_tier, Some(TierId::new("bulk")));
    assert_eq!(resource.base_tier, Some(TierId::new("fast")));
    assert_eq!(resource.tier_slot, Some(0));
    assert!(resource.role_locked && !resource.tier_locked);
    assert!(!r.handle_admin_replica_role(to_p(third)).ok);
}

#[test]
fn pending_inbound_decode_consumes_a_loan_permit_until_ack() {
    use keel_router::wire::{AdminReplicaResourceReq, AdminReplicaRoleReq};
    let mut cfg = config();
    cfg.groups[0].borrowing.max_borrowed_replicas = Some(1);
    let mut r = QosPolicy::default()
        .with_qos(cfg)
        .unwrap()
        .into_router("alpha", Default::default())
        .unwrap();
    let producer = add(&mut r, "alpha", "p", ReplicaRole::Prefill, "");
    let other = add(&mut r, "alpha", "p2", ReplicaRole::Prefill, "");
    add(&mut r, "alpha", "d", ReplicaRole::Decode, "bulk");
    let req = |replica_id| AdminReplicaRoleReq {
        replica_id,
        expected_generation: 0,
        role: ReplicaRole::Decode,
        tier: Some(TierId::new("fast")),
        restart: false,
    };
    assert!(r.handle_admin_replica_role(req(producer)).ok);
    assert!(!r.handle_admin_replica_role(req(other)).ok);
    assert!(r.submit_job(job("alpha", 1)).accepted);
    let pending = moves(&mut r);
    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0].replica_id, producer);
    r.on_replica_role_applied(&pending[0]);
    let update = AdminReplicaResourceReq {
        replica_id: producer,
        expected_generation: 1,
        adopt_current: true,
        locked: Some(false),
        role_locked: Some(true),
        preemptible: Some(false),
        ..Default::default()
    };
    r.update_replica_resource(update).unwrap();
    let b = &r.resources()[&producer];
    assert_eq!(b.home_role, ReplicaRole::Prefill);
    assert_eq!(b.base_role, ReplicaRole::Decode);
    assert_eq!(b.base_tier, Some(TierId::new("fast")));
    assert_eq!(b.tier_slot, Some(0));
    assert!(b.role_locked && !b.tier_locked && !b.preemptible);
}

#[test]
fn runtime_policy_replacement_preserves_acknowledged_tier_cooldown() {
    let mut cfg = config();
    cfg.groups[0].borrowing.preempt_order = vec!["bulk".into()];
    let mut r = QosPolicy::default()
        .with_qos(cfg.clone())
        .unwrap()
        .into_router("alpha", Default::default())
        .unwrap();
    add(&mut r, "alpha", "p", ReplicaRole::Prefill, "");
    let d1 = add(&mut r, "alpha", "d1", ReplicaRole::Decode, "bulk");
    let d2 = add(&mut r, "alpha", "d2", ReplicaRole::Decode, "bulk");
    assert!(r.submit_job(job("alpha", 1)).accepted);
    let first = moves(&mut r);
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].replica_id, d1);
    cfg.groups[0].borrowing.preempt_order = vec![format!("replica:{}", d2.0)];
    let install = |r: &mut TestRouter| {
        r.set_resource_policy(keel_qos::QosPlanner::new(
            "alpha".into(),
            cfg.clone(),
            Default::default(),
        ))
    };
    install(&mut r);
    r.on_replica_role_applied(&first[0]);
    install(&mut r);
    for id in 2..6 {
        assert!(r.submit_job(job("alpha", id)).accepted);
    }
    assert!(moves(&mut r).is_empty());
    assert!(r.cluster().replica(d2).unwrap().pending_role.is_none());
}

#[test]
fn inflight_pressure_respects_free_and_already_bound_decode_seats() {
    let mut cfg = config();
    cfg.groups[0].decode.preempt_batch = 2;
    cfg.groups[0].borrowing.queue_on_failover = false;
    cfg.groups[0].borrowing.allow_borrow = false;
    cfg.groups[1].decode.pd_lend_below_batch = Some(4);
    cfg.rebalance.pd_balance = true;
    cfg.rebalance.elastic = keel_qos::ElasticPdConfig {
        enabled: true,
        mode: keel_qos::ElasticMode::Observe,
        min_prefill_backlog_ms: 10,
        idle_backlog_ms: 1,
        protect_order: vec!["bulk".into()],
        ..Default::default()
    };
    let mut r = QosPolicy::default()
        .with_qos(cfg.clone())
        .unwrap()
        .into_router("model", Default::default())
        .unwrap();
    let p = add(&mut r, "model", "p", ReplicaRole::Prefill, "");
    let d = add(&mut r, "model", "fast", ReplicaRole::Decode, "fast");
    add(&mut r, "model", "b1", ReplicaRole::Decode, "bulk");
    add(&mut r, "model", "b2", ReplicaRole::Decode, "bulk");
    for id in 1..=2 {
        assert!(r.submit_job(prompt(id, 16)).accepted);
    }
    let issued = dispatch(&mut r);
    assert_eq!(issued.len(), 2);
    assert_eq!(r.prefill_queue_len(), 0);
    assert_eq!(r.resources()[&p].active_prefills, 2);

    // Resample the same leases without relying on the periodic wall clock.
    let decision = |r: &mut TestRouter, cfg: &QosConfig| {
        r.try_set_resource_policy(keel_qos::QosPlanner::new(
            "model".into(),
            cfg.clone(),
            Default::default(),
        ))
        .unwrap();
        assert!(moves(r).is_empty());
        let status = r.admin_cluster_status().qos.unwrap().elastic;
        status.pools[0].last_elastic_decision.clone()
    };
    // One seat covers only the retained prompt. Two cover both leases.
    cfg.groups[0].decode.preempt_batch = 1;
    assert_eq!(decision(&mut r, &cfg), "hold");
    cfg.groups[0].decode.preempt_batch = 2;
    assert_eq!(decision(&mut r, &cfg), "pressure_borrow");

    // Each prompt costs 15.36 ms. A half-complete suffix costs 7.68 ms,
    // including its submitted rows. Loading cannot drive expansion either.
    let lease = issued[0].lease;
    let update = |r: &mut TestRouter, remaining, submitted, loading| {
        let rep = r.cluster_mut().replica_mut(p).unwrap();
        let work = rep.prefill_work.get_mut(&lease).unwrap();
        work.remaining = remaining;
        work.submitted = submitted;
        work.loading = loading;
    };
    update(&mut r, 512, 384, false);
    assert_eq!(decision(&mut r, &cfg), "hold");
    update(&mut r, 1024, 0, true);
    assert_eq!(decision(&mut r, &cfg), "hold");
    update(&mut r, 0, 0, false);
    assert_eq!(decision(&mut r, &cfg), "hold");
    update(&mut r, 1024, 0, false);
    assert_eq!(decision(&mut r, &cfg), "pressure_borrow");

    // Each binding consumes one seat and removes one unbound arrival.
    for (i, cmd) in issued.iter().enumerate() {
        r.on_prefill_lead_trigger(keel_router::wire::PrefillLeadTriggerMsg {
            req_id: cmd.job.req_id,
            replica_id: p,
            prefill_lease: cmd.lease,
            computed_tokens: 0,
            remaining_tokens: 1024,
            ready_full_pages: 0,
            remaining_steps_est: 1,
        });
        assert_eq!(r.resources()[&d].active_decodes, i as u32 + 1);
        assert_eq!(decision(&mut r, &cfg), "pressure_borrow");
    }
}

#[test]
fn acknowledged_loans_share_early_bindings_queued_handoffs_and_backfill() {
    use keel_router::{
        DecodeDecision, DecodeJobView, DecodePolicy, DecodeSchedView, HandoffLocation,
        QueuedDecodeView,
    };
    use std::time::Duration;

    for origin in [ReplicaRole::Prefill, ReplicaRole::Decode] {
        let mut cfg = config();
        cfg.groups[0].decode.preempt_batch = 8;
        cfg.groups[0].borrowing.return_hold_ms = 10_000;
        if origin == ReplicaRole::Prefill {
            cfg.groups[0].borrowing.accept_idle_prefill = true;
            cfg.rebalance.pd_balance = true;
            cfg.rebalance.elastic = keel_qos::ElasticPdConfig {
                enabled: true,
                mode: keel_qos::ElasticMode::Enforce,
                idle_hold_ms: 0,
                idle_decode_order: vec!["fast".into()],
                ..Default::default()
            };
        } else {
            cfg.groups[0].borrowing.min_replicas = 2;
        }
        let mut r = QosPolicy::default()
            .with_qos(cfg)
            .unwrap()
            .into_router("model", Default::default())
            .unwrap();
        let home = add(&mut r, "model", "home", ReplicaRole::Decode, "fast");
        let loan = add(&mut r, "model", "loan", origin, "bulk");
        let producer = add(&mut r, "model", "p", ReplicaRole::Prefill, "");
        if origin == ReplicaRole::Decode {
            assert!(r.submit_job(prompt(1, 16)).accepted);
        }
        let commands = moves(&mut r);
        assert_eq!(commands.len(), 1);
        assert_eq!(commands[0].replica_id, loan);
        r.on_replica_role_applied(&commands[0]);
        assert!(moves(&mut r).is_empty());
        let resource = &r.resources()[&loan];
        assert_eq!(resource.base_role, origin);
        assert_eq!(resource.limits.decode, Some(8));
        if origin == ReplicaRole::Prefill {
            assert_eq!(resource.last_role_reason.as_deref(), Some("idle_lend"));
        }

        let tier = TierId::new("fast");
        let p = r.cluster().replica(producer).unwrap();
        let d = r.cluster().replica(home).unwrap();
        let extra = r.cluster().replica(loan).unwrap();
        let handoff = |id| QueuedDecodeView {
            job: DecodeJobView {
                req_id: ReqId(id),
                model_id: "model",
                tier: &tier,
                priority: 0,
                prompt_tokens: 256,
                max_new_tokens: 17,
                prefill_replica: Some(p),
                prefill_node: p.node_id,
                location: HandoffLocation::OnPrefillGpu,
                wait_time: Duration::ZERO,
                policy_meta: &[],
            },
            cumulative_wait: Duration::ZERO,
            remaining_wait: None,
            replicas: vec![d, extra],
            local_pages: vec![(home, 0), (loan, 0)],
        };
        let mut policy = r.policy().clone();
        let mut busy = d.clone();
        busy.load.active_seqs = 4;
        let mut single = handoff(2);
        single.replicas[0] = &busy;
        let mut paused = r.resources().clone();
        paused.get_mut(&loan).unwrap().limits.decode = Some(0);
        for (resources, expected) in [(r.resources(), loan), (&paused, home)] {
            let decision =
                policy.schedule_with_resources(&single.job, &single.tier_view(), resources);
            assert!(
                matches!(decision, DecodeDecision::Dispatch { replica_id, .. } if replica_id == expected)
            );
        }

        let queued = [3, 4, 5, 6].map(handoff);
        for mut matcher in [
            policy.clone(),
            policy.with_decode_matcher(|_, rows| vec![None; rows.len()]),
        ] {
            let placements = matcher.plan_decode(&DecodeSchedView {
                queued: &queued,
                resources: r.resources(),
            });
            assert_eq!(placements.len(), 4);
            let mut targets: Vec<_> = placements
                .iter()
                .map(|p| match p.decision {
                    DecodeDecision::Dispatch { replica_id, .. } => replica_id,
                    _ => panic!("both decoders have sufficient capacity"),
                })
                .collect();
            targets.sort_unstable();
            assert_eq!(targets, [home, home, loan, loan]);
        }
    }
}

#[test]
fn elastic_slot_is_reserved_across_policy_replacement_until_generation_ack() {
    let mut cfg = config();
    cfg.groups[0].borrowing.accept_idle_prefill = true;
    cfg.rebalance.pd_balance = true;
    cfg.rebalance.elastic = keel_qos::ElasticPdConfig {
        enabled: true,
        mode: keel_qos::ElasticMode::Enforce,
        idle_hold_ms: 0,
        idle_decode_order: vec!["fast".into(), "fast".into()],
        ..Default::default()
    };
    let mut r = QosPolicy::default()
        .with_qos(cfg.clone())
        .unwrap()
        .into_router("alpha", Default::default())
        .unwrap();
    let first = add(&mut r, "alpha", "p1", ReplicaRole::Prefill, "");
    let second = add(&mut r, "alpha", "p2", ReplicaRole::Prefill, "");
    add(&mut r, "alpha", "p3", ReplicaRole::Prefill, "");
    add(&mut r, "alpha", "d", ReplicaRole::Decode, "fast");
    let commands = moves(&mut r);
    assert_eq!(commands.len(), 1);
    let cmd = &commands[0];
    assert!(!cmd.restart);
    assert_eq!(cmd.replica_id, first);
    let install = |r: &mut TestRouter| {
        r.tune_policy_with_resources(
            QosPolicy::default().with_qos(cfg.clone()).unwrap(),
            keel_qos::QosPlanner::new("alpha".into(), cfg.clone(), Default::default()),
        )
        .unwrap();
    };
    install(&mut r);
    assert!(r.validate_idle_decode_order(&["bulk".into()]).is_err());
    let mut unsafe_edit = cfg.clone();
    unsafe_edit.rebalance.elastic.idle_decode_order[0] = "bulk".into();
    let replace = |r: &mut TestRouter, next: &QosConfig| {
        r.try_set_resource_policy(keel_qos::QosPlanner::new(
            "alpha".into(),
            next.clone(),
            Default::default(),
        ))
    };
    assert!(replace(&mut r, &unsafe_edit).is_err());
    let mut stale = cmd.clone();
    stale.generation += 1;
    r.on_replica_role_applied(&stale);
    let policy = r.admin_cluster_status().qos.unwrap();
    let pool = &policy.elastic.pools[0];
    assert_eq!(pool.pending, Some(first));
    assert!(pool.loans.is_empty() && pool.last_loan_ack_ms.is_none());
    assert!(
        r.request_role_change(keel_router::wire::AdminReplicaRoleReq {
            replica_id: second,
            role: ReplicaRole::Decode,
            tier: Some(TierId::new("fast")),
            restart: false,
            expected_generation: 0,
        })
        .is_err()
    );
    moves(&mut r);
    assert!(r.cluster().replica(second).unwrap().pending_role.is_none());
    let mut paused = cfg.clone();
    paused.rebalance.elastic.enabled = false;
    replace(&mut r, &paused).unwrap();
    r.on_replica_role_applied(cmd);
    let committed = r.admin_cluster_status().qos.unwrap().elastic;
    assert_eq!(committed.mode, "off");
    assert_eq!(committed.pools[0].occupied_slots[&0], first);
    assert!(committed.pools[0].last_loan_ack_ms.is_some());
    assert!(replace(&mut r, &unsafe_edit).is_err());
    install(&mut r);
    assert!(moves(&mut r).is_empty());
    let status = r.admin_cluster_status().qos.unwrap().elastic;
    assert_eq!(status.pools[0].occupied_slots[&0], first);
    assert_eq!(status.pools[0].loans[0].home_role, ReplicaRole::Prefill);
    assert_eq!(status.pools[0].loans, committed.pools[0].loans);
    assert_eq!(r.resources()[&first].base_role, ReplicaRole::Prefill);
    assert!(r.validate_idle_decode_order(&["fast".into()]).is_ok());
    r.cluster_mut().replica_mut(first).unwrap().admin_draining = true;
    install(&mut r);
    assert!(moves(&mut r).is_empty());
    assert!(replace(&mut r, &unsafe_edit).is_err());
    r.cluster_mut().replica_mut(first).unwrap().admin_draining = false;
    install(&mut r);
    assert!(moves(&mut r).is_empty());
    let restored = r.admin_cluster_status().qos.unwrap().elastic;
    assert_eq!(restored.pools[0].loans, committed.pools[0].loans);
    assert_eq!(restored.pools[0].occupied_slots[&0], first);
}

#[test]
fn rejected_elastic_ack_releases_slot_without_spending_cooldown() {
    let mut cfg = config();
    cfg.groups[0].borrowing.accept_idle_prefill = true;
    cfg.rebalance.pd_balance = true;
    cfg.rebalance.elastic = keel_qos::ElasticPdConfig {
        enabled: true,
        mode: keel_qos::ElasticMode::Enforce,
        idle_hold_ms: 0,
        idle_decode_order: vec!["fast".into()],
        ..Default::default()
    };
    let mut r = QosPolicy::default()
        .with_qos(cfg)
        .unwrap()
        .into_router("alpha", Default::default())
        .unwrap();
    let id = add(&mut r, "alpha", "p1", ReplicaRole::Prefill, "");
    add(&mut r, "alpha", "p2", ReplicaRole::Prefill, "");
    add(&mut r, "alpha", "d", ReplicaRole::Decode, "fast");
    let mut invalid = moves(&mut r).remove(0);
    invalid.capabilities = Some(r.cluster().replica(id).unwrap().capabilities.clone());
    r.on_replica_role_applied(&invalid);
    let policy = r.admin_cluster_status().qos.unwrap();
    let pool = &policy.elastic.pools[0];
    assert!(pool.pending.is_none() && pool.projected_slot.is_none());
    assert!(pool.last_loan_ack_ms.is_none() && pool.occupied_slots.is_empty());
    assert!(r.validate_idle_decode_order(&[]).is_ok());
    assert_eq!(moves(&mut r)[0].replica_id, id);
}

#[test]
fn elastic_loans_preserve_pool_local_permits_across_drain_abort_and_floor_recall() {
    let mut cfg = config();
    cfg.groups[0].borrowing.accept_idle_prefill = true;
    cfg.groups[0].borrowing.max_borrowed_replicas = Some(1);
    cfg.rebalance.pd_balance = true;
    cfg.rebalance.cooldown_ms = 0;
    cfg.rebalance.elastic = keel_qos::ElasticPdConfig {
        enabled: true,
        mode: keel_qos::ElasticMode::Enforce,
        idle_hold_ms: 0,
        idle_decode_order: vec!["fast".into(), "fast".into()],
        ..Default::default()
    };
    let mut r = QosPolicy::default()
        .with_qos(cfg.clone())
        .unwrap()
        .into_router(ModelScope::All, Default::default())
        .unwrap();
    let [alpha, beta] = ["alpha", "beta"].map(|model| {
        add(&mut r, model, "d", ReplicaRole::Decode, "fast");
        ["p1", "p2", "p3"].map(|name| add(&mut r, model, name, ReplicaRole::Prefill, ""))
    });
    let resample = |r: &mut TestRouter| {
        r.try_set_resource_policy(keel_qos::QosPlanner::for_models(
            ModelScope::All,
            cfg.clone(),
            Default::default(),
        ))
        .unwrap();
        moves(r)
    };
    let mut issued = moves(&mut r);
    issued.sort_by_key(|cmd| cmd.replica_id);
    assert_eq!(issued.len(), 2);
    assert_eq!(issued[0].replica_id, alpha[0]);
    assert_eq!(issued[1].replica_id, beta[0]);
    r.on_replica_role_applied(&issued[0]);
    r.cluster_mut()
        .replica_mut(alpha[0])
        .unwrap()
        .admin_draining = true;

    // The unavailable loan still consumes alpha's only permit. A failed
    // transition in beta releases its reservation without touching alpha.
    let mut rejected = issued[1].clone();
    rejected.capabilities = Some(r.cluster().replica(beta[0]).unwrap().capabilities.clone());
    r.on_replica_role_applied(&rejected);
    let retry = resample(&mut r);
    assert_eq!(retry.len(), 1);
    assert_eq!(retry[0].replica_id, beta[0]);
    r.on_replica_role_applied(&retry[0]);
    assert!(resample(&mut r).is_empty());
    let pools = r.admin_cluster_status().qos.unwrap().elastic.pools;
    assert_eq!(pools.len(), 2);
    for (pool, owner) in pools.iter().zip([alpha[0], beta[0]]) {
        assert_eq!(pool.occupied_slots.len(), 1);
        assert_eq!(pool.occupied_slots[&0], owner);
        assert!(pool.pending.is_none());
    }

    // Losing both home producers bypasses residence in alpha alone.
    for (i, id) in alpha.into_iter().enumerate() {
        r.cluster_mut().replica_mut(id).unwrap().admin_draining = i != 0;
    }
    let recall = resample(&mut r);
    assert_eq!(recall.len(), 1);
    assert_eq!(recall[0].replica_id, alpha[0]);
    assert_eq!(recall[0].role, ReplicaRole::Prefill);
    r.on_replica_role_applied(&recall[0]);
    assert!(resample(&mut r).is_empty());
    let after = r.admin_cluster_status().qos.unwrap().elastic.pools;
    assert!(after[0].loans.is_empty() && after[0].occupied_slots.is_empty());
    assert_eq!(after[1].loans, pools[1].loans);
    assert_eq!(after[1].occupied_slots, pools[1].occupied_slots);
}

/// Use a remote prefix and hold one slot per producer so every job reaches
/// placement, but stays queued across repetitions.
#[test]
#[ignore = "release CPU benchmark with 500 long prompts"]
fn router_long_prefix_cpu() {
    use keel_engine_protocol::{StdTokenFilter, generation::GenerationOptions};
    use keel_router::AdmitParams;
    use std::{hint::black_box, time::Instant};

    const PAGES: u32 = 5000;
    let mut r = Router::new(
        QosPolicy::default(),
        RouterConfig {
            heartbeat_timeout: None,
            max_prefill_queue_bytes: 1 << 30,
            incremental_prefill_min_pages: 0,
            max_pinned_queue_pages: 0,
            ..Default::default()
        },
    );
    let mut register = |name: &str, role| {
        add_sized(&mut r, "model", name, role, "fast", PAGES, |caps| {
            caps.kv_kinds[0].schema =
                serde_json::from_value(serde_json::json!({"layout":"shared"})).unwrap();
        })
    };
    let source = register("source", ReplicaRole::Decode);
    let producers: Vec<_> = (0..20)
        .map(|i| register(&i.to_string(), ReplicaRole::Prefill))
        .collect();
    let mut j = prompt(1, PAGES);
    j.engine_extra = GenerationOptions {
        filter: Some(StdTokenFilter {
            banned_ids: vec![900],
            logit_biases: (0..128).map(|id| (id, 0.25)).collect(),
        }),
        ..Default::default()
    }
    .encode()
    .unwrap()
    .into();
    let allocate = |router: &mut TestRouter, id, pages, hit| {
        let (cluster, cache) = router.cluster_and_cache_mut();
        let rep = cluster.replica(id).unwrap();
        cache
            .admit(
                cluster,
                &AdmitParams {
                    domain: &rep.domain,
                    workspace: rep.workspace_pool,
                    dst_node: rep.node_id,
                    keys: &j.page_keys,
                    max_use_pages: hit,
                    need_boundary: &[],
                    total_pages: pages,
                    private_slots: &[],
                    snapshots: None,
                    accounted_pages: 0,
                },
                |_, candidates| candidates.first().map(|c| c.slot),
            )
            .unwrap()
    };
    let seed = allocate(&mut r, source, PAGES, 0);
    for &key in &j.page_keys {
        r.cache_mut().seal(seed.lease, key, &[]).unwrap();
    }
    for _ in 0..3 {
        let now = Instant::now();
        let copy = allocate(&mut r, producers[0], PAGES, PAGES);
        eprintln!("admit_us={}", now.elapsed().as_micros());
        assert_eq!(copy.owned_loads.len(), PAGES as usize);
        r.cache_mut()
            .finish_load(copy.load_ticket.unwrap(), false)
            .unwrap();
        r.cache_mut().release(copy.lease).unwrap();
    }
    for &id in &producers {
        allocate(&mut r, id, 1, 0);
    }
    for id in 1..=500 {
        let mut queued = j.clone();
        queued.req_id = ReqId(id);
        let reply = r.submit_job(queued);
        assert!(reply.accepted, "{:?}", reply.reject_error);
    }
    for _ in 0..3 {
        let reps: Vec<_> = producers
            .iter()
            .map(|&id| r.cluster().replica(id).unwrap())
            .collect();
        let now = Instant::now();
        for _ in 0..500 {
            for &rep in &reps {
                assert!(black_box(&j).meets_generation_limits(black_box(rep)));
            }
        }
        eprintln!("eligible_us={}", now.elapsed().as_micros());
        let now = Instant::now();
        let routes = r.cache().prefix_routes(r.cluster());
        for _ in 0..500 {
            for &rep in &reps {
                assert_eq!(
                    routes.reachable_prefix(
                        &rep.domain,
                        rep.workspace_pool,
                        black_box(&j.page_keys),
                        &[],
                        PAGES
                    ),
                    PAGES
                );
            }
        }
        eprintln!("reachable_us={}", now.elapsed().as_micros());
        let now = Instant::now();
        r.step();
        eprintln!("step_us={}", now.elapsed().as_micros());
        assert_eq!(r.prefill_queue_len(), 500);
    }
    // Exercise a nonuniform source set and a different tip for every job.
    r.cluster_mut().replica_mut(producers[0]).unwrap().healthy = false;
    for _ in 0..3 {
        let reps: Vec<_> = producers[1..]
            .iter()
            .map(|&id| r.cluster().replica(id).unwrap())
            .collect();
        let now = Instant::now();
        let routes = r.cache().prefix_routes(r.cluster());
        for depth in PAGES - 499..=PAGES {
            for &rep in &reps {
                assert_eq!(
                    routes.reachable_chain_prefix(
                        &rep.domain,
                        rep.workspace_pool,
                        black_box(&j.page_keys),
                        depth
                    ),
                    depth
                );
            }
        }
        eprintln!("partial_routes_us={}", now.elapsed().as_micros());
    }
    r.cluster_mut().replica_mut(producers[0]).unwrap().healthy = true;
    for id in producers {
        r.cluster_mut().replica_mut(id).unwrap().load.active_seqs = 8;
    }
    for _ in 0..3 {
        let now = Instant::now();
        r.step();
        eprintln!("full_step_us={}", now.elapsed().as_micros());
        assert_eq!(r.prefill_queue_len(), 500);
    }
}

#[test]
fn recall_prefers_empty_then_releasable_bindings_over_live_decodes() {
    for (active, expected_index) in [(0, 0), (2, 1)] {
        let mut cfg = config();
        cfg.groups[0].decode.preempt_batch = 8;
        cfg.groups[0].borrowing.accept_idle_prefill = true;
        cfg.rebalance.pd_balance = true;
        cfg.rebalance.cooldown_ms = 0;
        cfg.rebalance.elastic = keel_qos::ElasticPdConfig {
            enabled: true,
            mode: keel_qos::ElasticMode::Enforce,
            idle_hold_ms: 0,
            min_loan_ms: 0,
            min_prefill_backlog_ms: 20,
            idle_backlog_ms: 1,
            idle_decode_order: vec!["fast".into(), "fast".into()],
            ..Default::default()
        };
        let mut r = QosPolicy::default()
            .with_qos(cfg.clone())
            .unwrap()
            .into_router("model", Default::default())
            .unwrap();
        let [first, second, producer] =
            ["p1", "p2", "p3"].map(|name| add(&mut r, "model", name, ReplicaRole::Prefill, ""));
        let base = add(&mut r, "model", "home", ReplicaRole::Decode, "fast");
        let resample = |r: &mut TestRouter| {
            r.try_set_resource_policy(keel_qos::QosPlanner::new(
                "model".into(),
                cfg.clone(),
                Default::default(),
            ))
            .unwrap();
            moves(r)
        };
        for expected in [first, second] {
            let cmds = resample(&mut r);
            assert_eq!(cmds.len(), 1);
            assert_eq!(cmds[0].replica_id, expected);
            r.on_replica_role_applied(&cmds[0]);
        }
        assert!(r.submit_job(prompt(1, 16)).accepted);
        let running = dispatch(&mut r);
        assert_eq!(running.len(), 1);
        assert_eq!(running[0].replica_id, producer);
        assert_eq!(r.cluster().replica(second).unwrap().pending_role, None);
        // Only the last loan can serve the lead trigger. A base decoder and
        // the first loan subsequently free their seats before the next sample.
        for id in [base, first] {
            r.cluster_mut().replica_mut(id).unwrap().load.active_seqs = 8;
        }
        r.on_prefill_lead_trigger(keel_router::wire::PrefillLeadTriggerMsg {
            req_id: running[0].job.req_id,
            replica_id: producer,
            prefill_lease: running[0].lease,
            computed_tokens: 960,
            remaining_tokens: 64,
            ready_full_pages: 15,
            remaining_steps_est: 1,
        });
        for id in [base, first] {
            r.cluster_mut().replica_mut(id).unwrap().load.active_seqs = 0;
        }
        let reserved = r.cluster().replica(second).unwrap();
        assert_eq!((reserved.load.active_seqs, reserved.reserved_seqs), (0, 1));
        r.cluster_mut().replica_mut(first).unwrap().load.active_seqs = active;
        assert!(r.submit_job(prompt(2, 16)).accepted);
        let mut high = cfg.clone();
        high.rebalance.elastic.min_prefill_backlog_ms = 2;
        r.try_set_resource_policy(keel_qos::QosPlanner::new(
            "model".into(),
            high,
            Default::default(),
        ))
        .unwrap();
        let _ = moves(&mut r);
        let status = r.admin_cluster_status().qos.unwrap().elastic;
        assert_eq!(
            status.pools[0].candidate,
            Some([first, second][expected_index])
        );
        assert_eq!(status.pools[0].last_elastic_decision, "pressure_recall");
        assert_eq!(r.resources()[&second].active_decodes, 1);
    }
}
