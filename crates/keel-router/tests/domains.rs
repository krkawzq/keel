mod fixtures;

use fixtures::{make_job, register_req, test_caps};
use keel_router::policy::defaults::{DefaultRouterPolicy, default_policy};
use keel_router::wire::{ManagedRegistration, ReplicaRegistration, RunPrefillCmd};
use keel_router::{
    CacheDomain, NodeId, PreprocessedJob, ReplicaId, ReplicaRole, Router, RouterAction,
    RouterConfig, TierId,
};

type TestRouter = Router<DefaultRouterPolicy>;

fn register(
    router: &mut TestRouter,
    name: &str,
    page_tokens: u32,
    role: ReplicaRole,
    width: u32,
) -> (NodeId, ReplicaId, CacheDomain) {
    let mut caps = test_caps("model", 1);
    caps.page_tokens = page_tokens;
    caps.replay = Some(Default::default());
    caps.cache_compat = format!("{width:032x}");
    let first = &caps.kv_kinds[0].ranks[0];
    caps.kv_kinds[0].ranks = (0..width)
        .map(|rank| {
            let mut spec = first.clone();
            spec.rank = rank;
            spec.gpu_ordinal = Some(rank);
            spec
        })
        .collect();
    let domain = CacheDomain::of(&caps);
    let registration = ReplicaRegistration::Managed(ManagedRegistration {
        base_slots_per_kind: vec![],
        active_slots_per_kind: vec![],
        receipt: None,
        ep_name: name.into(),
        role,
        tier: role.can_decode().then(|| TierId::new("fast")),
        capabilities: caps,
        slots_per_kind: vec![20],
        exports: vec![],
    });
    let reply = router
        .register_node(
            register_req(name, None, vec![], vec![registration]),
            None,
            None,
        )
        .unwrap();
    (reply.node_id, reply.replicas[0].replica_id, domain)
}

fn job(id: u64, domain: &CacheDomain) -> PreprocessedJob {
    let mut job = make_job(id, "model", (0..33).collect(), vec![]);
    job.cache_domain = Some(domain.clone());
    job.derive_page_keys().unwrap();
    job
}

fn take(router: &mut TestRouter) -> Vec<RunPrefillCmd> {
    router.step();
    router
        .take_actions()
        .into_iter()
        .filter_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } => Some(cmd),
            RouterAction::JobFailed { msg, .. } => panic!("unexpected failure {:?}", msg.error),
            _ => None,
        })
        .collect()
}

#[test]
fn queued_hint_moves_to_a_live_end_to_end_path_and_rehashes_pages() {
    let mut router = Router::new(
        default_policy(),
        RouterConfig {
            reject_when_no_healthy_replicas: true,
            ..Default::default()
        },
    );
    let (_, p4, a) = register(&mut router, "a", 4, ReplicaRole::Hybrid, 4);
    let (_, p8, b) = register(&mut router, "b", 8, ReplicaRole::Hybrid, 8);
    let j = job(1, &a);
    let expected = job(1, &b);
    assert!(router.submit_job(j).accepted);
    router
        .cluster_mut()
        .replica_mut(p4)
        .unwrap()
        .load
        .active_seqs = 1;
    let actions = take(&mut router);
    assert_eq!(actions.len(), 1);
    assert_eq!(actions[0].replica_id, p8);
    assert_eq!(actions[0].job.cache_domain, expected.cache_domain);
    assert_eq!(actions[0].job.page_keys, expected.page_keys);
    assert_eq!(actions[0].job.tenant, expected.tenant);
}

#[test]
fn strict_admission_skips_domains_without_decoder_paths() {
    let mut router = Router::new(
        default_policy(),
        RouterConfig {
            reject_when_no_healthy_replicas: true,
            ..Default::default()
        },
    );
    let (_, _, a) = register(&mut router, "unpaired", 4, ReplicaRole::Prefill, 4);
    let (_, p8, b) = register(&mut router, "paired", 8, ReplicaRole::Hybrid, 8);
    assert!(router.submit_job(job(2, &a)).accepted);
    let actions = take(&mut router);
    assert_eq!(actions.len(), 1);
    assert_eq!(actions[0].replica_id, p8);
    assert_eq!(actions[0].job.page_keys, job(2, &b).page_keys);
}

#[test]
fn cold_planning_spreads_work_across_independent_domains() {
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let (_, p4, a) = register(&mut router, "one", 4, ReplicaRole::Hybrid, 4);
    let (_, p8, b) = register(&mut router, "two", 8, ReplicaRole::Hybrid, 8);
    for id in 1..=2 {
        assert!(router.submit_job(job(id, &a)).accepted);
    }
    let mut actions = take(&mut router);
    actions.sort_by_key(|c| c.replica_id);
    assert_eq!(actions.len(), 2);
    assert_eq!(actions[0].replica_id, p4);
    assert_eq!(actions[1].replica_id, p8);
    assert_eq!(actions[0].job.page_keys, job(1, &a).page_keys);
    assert_eq!(actions[1].job.page_keys, job(2, &b).page_keys);
    assert_ne!(actions[0].job.req_id, actions[1].job.req_id);
}

#[test]
fn failed_prefill_requeues_into_an_independent_namespace() {
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let (n, p4, a) = register(&mut router, "one", 4, ReplicaRole::Prefill, 4);
    let (_, p8, b) = register(&mut router, "two", 8, ReplicaRole::Prefill, 8);
    assert!(router.submit_job(job(1, &a)).accepted);
    let sent = take(&mut router);
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].replica_id, p4);
    router.on_node_down(n);
    let replay = take(&mut router);
    assert_eq!(replay.len(), 1);
    assert_eq!(replay[0].replica_id, p8);
    assert_eq!(replay[0].job.page_keys, job(1, &b).page_keys);
    assert_ne!(replay[0].lease, sent[0].lease);
}

#[test]
fn warm_other_domain_uses_its_own_keys_and_releases_its_pin_on_rebind() {
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let (_, p4, a) = register(&mut router, "one", 4, ReplicaRole::Hybrid, 4);
    let (node, p8, b) = register(&mut router, "two", 8, ReplicaRole::Hybrid, 8);
    let warm = job(1, &b);
    {
        let (cluster, cache) = router.cluster_and_cache_mut();
        let allocation = cache
            .admit(
                cluster,
                &keel_router::AdmitParams {
                    domain: &b,
                    workspace: cluster.replica(p8).unwrap().workspace_pool,
                    dst_node: node,
                    keys: &warm.page_keys,
                    total_pages: 4,
                    max_use_pages: 0,
                    need_boundary: &[],
                    private_slots: &[],
                    snapshots: None,
                    accounted_pages: 0,
                },
                |_, _| None,
            )
            .unwrap();
        for &key in &warm.page_keys {
            cache.seal(allocation.lease, key, &[]).unwrap();
        }
        cache.release(allocation.lease).unwrap();
    }
    // A request in an independent tenant cannot use the warm namespace.
    let mut other = job(2, &a);
    other.tenant = b"other".to_vec();
    other.derive_page_keys().unwrap();
    assert!(router.submit_job(other).accepted);
    assert_eq!(router.prefill_queue_pinned_pages(), 0);
    router.cancel_job(keel_router::ReqId(2));

    assert!(router.submit_job(job(3, &a)).accepted);
    assert_eq!(router.prefill_queue_pinned_pages(), 4);
    router.cluster_mut().replica_mut(p8).unwrap().admin_draining = true;
    let actions = take(&mut router);
    assert_eq!(router.prefill_queue_pinned_pages(), 0);
    assert_eq!(actions.len(), 1);
    assert_eq!(actions[0].replica_id, p4);
    assert_eq!(actions[0].job.page_keys, job(3, &a).page_keys);
    assert_eq!(actions[0].matched_pages, 0);
}

#[test]
fn queued_request_discovers_a_domain_after_waiting_without_workers() {
    let mut router = Router::new(
        default_policy(),
        RouterConfig {
            physical: keel_router::PhysicalNamespace::Shared,
            ..RouterConfig::default()
        },
    );
    let mut input = make_job(1, "model", (0..33).collect(), vec![]);
    input.billing = keel_router::BillingIdentity::Explicit(keel_router::BillSalt(13));
    struct BillingProbe(keel_router::BillingIdentity);
    impl keel_router::UsagePolicy for BillingProbe {
        fn domain<'a>(&'a self, job: &PreprocessedJob) -> Option<&'a str> {
            (job.billing == self.0).then_some("team")
        }
        fn observe(&mut self, _: &PreprocessedJob) -> keel_router::UsageObservation {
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
    }
    router = router.with_usage_policy(BillingProbe(input.billing));
    assert!(router.submit_job(input).accepted);
    assert!(take(&mut router).is_empty());
    let (_, p8, b) = register(&mut router, "late", 8, ReplicaRole::Hybrid, 8);
    let mut expected = job(1, &b);
    expected.resolve_page_keys(true).unwrap();
    let actions = take(&mut router);
    assert_eq!(actions.len(), 1);
    assert_eq!(actions[0].replica_id, p8);
    assert_eq!(actions[0].job.page_keys, expected.page_keys);
    assert!(actions[0].job.tenant.is_empty());
    assert_eq!(
        actions[0].job.billing,
        keel_router::BillingIdentity::Missing
    );
    assert_eq!(
        router.admin_cluster_status().cache_usage[0]
            .domain
            .as_deref(),
        Some("team")
    );
}

#[test]
fn rotation_visits_blocked_requests_despite_a_constant_arrival_stream() {
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let (_, p4, a) = register(&mut router, "one", 8, ReplicaRole::Hybrid, 4);
    let (_, p8, b) = register(&mut router, "two", 4, ReplicaRole::Hybrid, 8);
    router
        .cluster_mut()
        .replica_mut(p8)
        .unwrap()
        .load
        .active_seqs = 1;
    let long = |id| {
        let mut j = job(id, &a);
        j.tokens = (0..120).collect();
        j.derive_page_keys().unwrap();
        j
    };
    for id in 0..150 {
        assert!(router.submit_job(long(id)).accepted);
    }
    assert!(router.submit_job(job(150, &a)).accepted);
    router
        .cluster_mut()
        .replica_mut(p4)
        .unwrap()
        .load
        .active_seqs = 1;
    router
        .cluster_mut()
        .replica_mut(p8)
        .unwrap()
        .load
        .active_seqs = 0;
    for round in 0..4 {
        if let Some(cmd) = take(&mut router).pop() {
            assert_eq!(cmd.replica_id, p8);
            assert_eq!(cmd.job.req_id, keel_router::ReqId(150));
            assert_eq!(cmd.job.page_keys, job(1, &b).page_keys);
            return;
        }
        assert!(router.submit_job(long(151 + round)).accepted);
    }
    panic!("the eligible request was starved");
}

#[test]
fn full_queue_can_replace_a_view_without_overdrawing_the_budget() {
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let (_, p8, a) = register(&mut router, "first", 8, ReplicaRole::Hybrid, 8);
    let (_, _, _) = register(&mut router, "larger-keys", 4, ReplicaRole::Hybrid, 4);
    let (_, p2, c) = register(&mut router, "same-size", 8, ReplicaRole::Hybrid, 2);
    let input = job(1, &a);
    let bytes = input.approx_bytes();
    router.tune_limits(RouterConfig {
        max_prefill_queue_bytes: bytes,
        ..Default::default()
    });
    assert!(router.submit_job(input).accepted);
    router
        .cluster_mut()
        .replica_mut(p8)
        .unwrap()
        .load
        .active_seqs = 1;
    assert_eq!(
        router
            .admin_cluster_status()
            .group_load
            .iter()
            .map(|g| g.prefill_queue_bytes)
            .sum::<u64>(),
        bytes as u64
    );
    let sent = take(&mut router);
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].replica_id, p2);
    assert_eq!(sent[0].job.page_keys, job(1, &c).page_keys);
    assert!(router.submit_job(job(2, &a)).accepted);
}

#[test]
fn a_reopened_domain_finds_the_only_fitting_job_after_cancellations() {
    let mut router = Router::new(
        default_policy(),
        RouterConfig {
            reject_when_no_healthy_replicas: true,
            ..Default::default()
        },
    );
    let (_, wide, a) = register(&mut router, "wide", 8, ReplicaRole::Hybrid, 2);
    let (_, narrow, b) = register(&mut router, "narrow", 4, ReplicaRole::Hybrid, 1);
    let set_load = |r: &mut TestRouter, replica, active| {
        r.cluster_mut()
            .replica_mut(replica)
            .unwrap()
            .load
            .active_seqs = active;
    };
    set_load(&mut router, narrow, 1);
    for id in 1..=257 {
        let mut request = job(id, &a);
        if id != 257 {
            // Only the wide domain has space for this prompt.
            request.tokens = (0..120).collect();
            request.derive_page_keys().unwrap();
        }
        assert!(router.submit_job(request).accepted);
    }
    set_load(&mut router, wide, 1);
    assert!(take(&mut router).is_empty());
    for id in [1, 63, 64, 65, 128, 129, 256] {
        router.cancel_job(keel_router::ReqId(id));
    }
    assert!(take(&mut router).is_empty());
    set_load(&mut router, narrow, 0);
    let sent: Vec<_> = (0..10).flat_map(|_| take(&mut router)).collect();
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].replica_id, narrow);
    assert_eq!(sent[0].job.req_id, keel_router::ReqId(257));
    assert_eq!(sent[0].job.page_keys, job(257, &b).page_keys);
    assert_eq!(router.prefill_queue_len(), 249);

    set_load(&mut router, wide, 0);
    let sent = take(&mut router);
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].replica_id, wide);
    assert_eq!(sent[0].job.req_id, keel_router::ReqId(2));
    assert_eq!(router.prefill_queue_len(), 248);
}
