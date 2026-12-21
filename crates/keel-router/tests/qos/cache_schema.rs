use super::*;
use keel_router::{AdmitParams, ClusterCacheError};
use keel_scheduling::prefix::{CacheSchema, ShardingSpec};
use serde_json::json;

fn registration(name: &str, caps: Capabilities, role: ReplicaRole) -> RegisterNodeReq {
    let slots = vec![16; caps.kv_kinds.len()];
    RegisterNodeReq {
        proc_name: name.into(),
        control_ep: "cache".into(),
        link_addr: None,
        transport_peer_addr: name.into(),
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
                tier: role.can_decode().then(|| TierId::new("fast")),
                ep_name: name.into(),
                capabilities: caps,
                slots_per_kind: slots,
                exports: vec![],
            },
        )],
        node_id: None,
        incarnation: Default::default(),
        assignment_generation: 0,
    }
}

#[test]
fn span_schema_rejects_impossible_reservations_and_bad_routes_before_registration() {
    let mut caps = test_caps("test-model", 1);
    caps.kv_kinds[1].schema = serde_json::from_value(json!({
        "storage": "span", "align": 32, "max_object_bytes": 131, "arena_bytes": 352,
        "format": "state", "reusable": true, "independent": false
    }))
    .unwrap();
    let schema = CacheSchema::compile(&caps).unwrap();
    assert_eq!(schema.every_page, 1);
    assert_eq!(schema.request, 2);
    assert_eq!(schema.reusable, 2);
    assert_eq!(schema.independent, 0);
    assert_eq!(caps.span_spec(KindId(1)), Some((32, 131)));
    assert!(schema.validate_capacity(&[8, 2]).is_err());
    schema.validate_capacity(&[8, 3]).unwrap();

    let mut router = Router::new(default_policy(), RouterConfig::default());
    for (field, value) in [
        ("align", json!(3)),
        ("max_object_bytes", json!(0)),
        ("max_object_bytes", json!(257)),
        ("arena_bytes", json!(32)),
        ("arena_bytes", json!(133)),
        ("arena_bytes", json!(25600)),
        ("routes", json!([{"from":"a","to":"b","planner":"split"}])),
    ] {
        let mut bad = caps.clone();
        let mut schema = serde_json::to_value(&bad.kv_kinds[1].schema).unwrap();
        schema[field] = value;
        bad.kv_kinds[1].schema = serde_json::from_value(schema).unwrap();
        let req = registration("bad", bad, ReplicaRole::Hybrid);
        assert!(matches!(
            router.register_node(req, None, None),
            Err(ClusterCacheError::Other(_))
        ));
    }
    assert_eq!(router.cluster().all_replicas().count(), 0);
    let malformed = json!({"layout":"a","routes":[
        {"from":"a","to":"b","planner":"p"},
        {"from":"a","to":"b","planner":"q"}]});
    assert!(ShardingSpec::decode(malformed.to_string().as_bytes()).is_err());
    caps.kv_kinds.resize(65, caps.kv_kinds[0].clone());
    caps.extensions = json!({});
    for (i, k) in caps.kv_kinds.iter_mut().enumerate() {
        k.id = KindId(i as u16);
    }
    assert!(caps.validate().is_err());
}

#[test]
fn directed_route_requires_both_attestations_and_never_implies_reverse_prefix_load() {
    let route = json!({"from":"dual","to":"single","planner":"group"});
    let mut from = test_caps("test-model", 2);
    from.kv_kinds[0].schema =
        serde_json::from_value(json!({"layout":"dual","routes":[route]})).unwrap();
    let mut to = from.clone();
    to.kv_kinds[0].schema.layout = "single".into();
    let mut second = from.kv_kinds[0].ranks[0].clone();
    second.rank = 1;
    from.kv_kinds[0].ranks[0].parts[0].len = 512;
    second.parts[0].len = 512;
    from.kv_kinds[0].ranks.push(second);
    assert!(from.handoff_compatible(&to));
    assert!(!to.handoff_compatible(&from));
    assert!(!from.same_handoff_class(&to));
    let mut wrong = to.clone();
    wrong.kv_kinds[0].schema.routes[0].planner = "other".into();
    assert!(!from.handoff_compatible(&wrong));
    wrong = to.clone();
    wrong.cache_compat = format!("{:032x}", 0xdead_u128);
    assert!(!from.prefix_compatible(&wrong));
    assert!(!from.handoff_compatible(&wrong));

    let mut router = Router::new(default_policy(), RouterConfig::default());
    let a = router
        .register_node(
            registration("a", from.clone(), ReplicaRole::Prefill),
            None,
            None,
        )
        .unwrap();
    let b = router
        .register_node(registration("b", to, ReplicaRole::Decode), None, None)
        .unwrap();
    assert_eq!(router.cluster_info().routes.len(), 1);
    let (cluster, cache) = router.cluster_and_cache_mut();
    let left = a.replicas[0].workspace().unwrap();
    let right = b.replicas[0].workspace().unwrap();
    assert!(cluster.can_transfer(left.workspace_regions[0], right.workspace_regions[0]));
    assert!(!cluster.can_transfer(right.workspace_regions[0], left.workspace_regions[0]));
    let domain = CacheDomain::of(&from);
    let keys = [PageKey(17)];
    let req = |workspace, dst_node| AdmitParams {
        domain: &domain,
        workspace,
        dst_node,
        keys: &keys,
        max_use_pages: 1,
        need_boundary: &[],
        total_pages: 1,
        private_slots: &[],
        snapshots: None,
        accounted_pages: 0,
    };
    let producer = cache
        .admit(cluster, &req(right.workspace_pool, b.node_id), |_, _| None)
        .unwrap();
    cache.seal(producer.lease, keys[0], &[]).unwrap();
    cache.release(producer.lease).unwrap();
    assert_eq!(
        cache.query_prefix(&domain, &keys, &[], None).usable_pages,
        1
    );
    let other = cache
        .admit(cluster, &req(left.workspace_pool, a.node_id), |_, _| {
            panic!("unreachable source offered")
        })
        .unwrap();
    assert_eq!(other.matched_pages, 0);
    assert!(other.owned_loads.is_empty());
    cache.release(other.lease).unwrap();
}

#[test]
fn state_only_placement_uses_context_and_state_capacity_without_kv_pages() {
    let mut caps = test_caps("test-model", 2);
    caps.kv_kinds.remove(0);
    caps.kv_kinds[0].id = KindId(0);
    caps.extensions = json!({"max_context_tokens": 1024});
    caps.kv_kinds[0].schema.independent = true;
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let registered = router
        .register_node(registration("ssm", caps, ReplicaRole::Hybrid), None, None)
        .unwrap();
    let replica = router
        .cluster()
        .replica(registered.replicas[0].replica_id)
        .unwrap();
    assert_eq!(router.cache().workspace_capacity(replica), 256);
    assert_eq!(
        router.cache().pool_available_min(replica.workspace_pool),
        Some(16)
    );
    assert!(
        !router
            .submit_job(make_job(1, "fast", vec![1; 1009], vec![]))
            .accepted
    );
    assert!(
        router
            .submit_job(make_job(2, "fast", vec![1; 1008], vec![]))
            .accepted
    );
    router.step();
    let Some(RouterAction::RunPrefill { cmd, .. }) = router.take_actions().pop() else {
        panic!("state-only prefill was starved")
    };
    assert_eq!(cmd.job.req_id, ReqId(2));
    assert!(cmd.page_tables.is_empty());
    assert_eq!(cmd.matched_pages, 0);
}

#[test]
fn baseline_requires_a_directed_handoff_with_sufficient_context() {
    let route = json!({"from": "producer", "to": "decoder", "planner": "repack"});
    for strict in [false, true] {
        let mut router = Router::new(
            default_policy(),
            RouterConfig {
                reject_when_no_healthy_replicas: strict,
                ..Default::default()
            },
        );
        let mut isolated = test_caps("test-model", 1);
        isolated.kv_kinds[0].schema.layout = "isolated".into();
        let mut producer = isolated.clone();
        producer.kv_kinds[0].schema =
            serde_json::from_value(json!({"layout":"producer","routes":[route]})).unwrap();
        let mut decoder = producer.clone();
        decoder.kv_kinds[0].schema.layout = "decoder".into();

        router
            .register_node(
                registration("isolated", isolated.clone(), ReplicaRole::Prefill),
                None,
                None,
            )
            .unwrap();
        let chosen = router
            .register_node(
                registration("producer", producer, ReplicaRole::Prefill),
                None,
                None,
            )
            .unwrap();
        router
            .register_node(
                registration("decoder", decoder, ReplicaRole::Decode),
                None,
                None,
            )
            .unwrap();
        if strict {
            // This decoder can read the first producer's keys and fit the
            // prompt, but cannot serve the requested 16-token continuation.
            isolated.extensions["max_context_tokens"] = json!(18);
            router
                .register_node(
                    registration("short", isolated, ReplicaRole::Decode),
                    None,
                    None,
                )
                .unwrap();
        }
        for id in 1..=2 {
            assert!(
                router
                    .submit_job(make_job(id, "fast", vec![1; 4], vec![1]))
                    .accepted
            );
        }
        router.step();
        let dispatched: Vec<_> = router
            .take_actions()
            .into_iter()
            .filter_map(|action| match action {
                RouterAction::RunPrefill { cmd, .. } => Some(cmd.replica_id),
                _ => None,
            })
            .collect();
        assert_eq!(dispatched, [chosen.replicas[0].replica_id]);
        assert_eq!(router.prefill_queue_len(), 1);
    }
}

#[test]
fn retained_domain_checks_formats_and_normalizes_empty_groups() {
    let mut caps = test_caps("test-model", 1);
    caps.kv_kinds[0].schema = serde_json::from_value(json!({"format":"kv-a"})).unwrap();
    let mut peer = caps.clone();
    peer.kv_kinds[0].schema = serde_json::from_value(json!({
        "format":"kv-a", "rank_groups":[], "routes":[]
    }))
    .unwrap();
    assert!(caps.same_handoff_class(&peer));
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let node = router
        .register_node(registration("first", caps, ReplicaRole::Hybrid), None, None)
        .unwrap();
    router.on_node_down(node.node_id);
    peer.kv_kinds[0].schema.format = "kv-b".into();
    let count = router.cluster().all_nodes().count();
    assert!(
        router
            .register_node(
                registration("second", peer, ReplicaRole::Hybrid),
                None,
                None
            )
            .is_err()
    );
    assert_eq!(router.cluster().all_nodes().count(), count);
}

#[test]
fn contiguous_routes_require_equal_fixed_object_width() {
    let mut caps = test_caps("test-model", 1);
    caps.kv_kinds[0].schema = serde_json::from_value(
        json!({"layout":"p","routes":[{"from":"p","to":"d","planner":"contiguous_shards"}]}),
    )
    .unwrap();
    let mut peer = caps.clone();
    peer.kv_kinds[0].schema.layout = "d".into();
    assert!(caps.handoff_compatible(&peer));
    peer.kv_kinds[0].ranks[0].parts[0].len /= 2;
    assert!(!caps.handoff_compatible(&peer));
    caps.kv_kinds[0].schema.storage = keel_engine_protocol::CacheStorage::Span;
    caps.kv_kinds[0].schema.max_object_bytes = 128;
    assert!(CacheSchema::compile(&caps).is_err());
}

#[test]
fn rejected_seal_cannot_shift_a_later_page_into_its_slot() {
    let caps = test_caps("test-model", 1);
    let domain = CacheDomain::of(&caps);
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let node = router
        .register_node(registration("a", caps, ReplicaRole::Hybrid), None, None)
        .unwrap();
    let (cluster, cache) = router.cluster_and_cache_mut();
    let req = AdmitParams {
        domain: &domain,
        workspace: node.replicas[0].workspace().unwrap().workspace_pool,
        dst_node: node.node_id,
        keys: &[],
        max_use_pages: 0,
        need_boundary: &[],
        total_pages: 2,
        private_slots: &[],
        snapshots: None,
        accounted_pages: 0,
    };
    let grant = cache.admit(cluster, &req, |_, _| None).unwrap();
    let page = grant.page_tables[0].1[0];
    assert!(cache.seal(grant.lease, PageKey(71), &[page]).is_err());
    assert!(cache.seal(grant.lease, PageKey(72), &[]).is_err());
    cache.release(grant.lease).unwrap();
    assert_eq!(
        cache
            .query_prefix(&domain, &[PageKey(72)], &[], None)
            .usable_pages,
        0
    );
}

/// A replicated producer and a striped consumer share the same prefix and model
/// identities. Their request state is owned only by the sampler rank.
fn attested(name: &str, role: ReplicaRole, striped: bool) -> RegisterNodeReq {
    use keel_engine_protocol::*;
    let mut caps = test_caps("test-model", 4);
    caps.features.push("supervised_restart_v1".into());
    for k in &mut caps.kv_kinds {
        k.ranks[0].part_ids.push(k.name.clone());
    }
    let page = &mut caps.kv_kinds[0];
    page.schema.layout = if striped { "stripe" } else { "whole" }.into();
    page.schema.replicated = !striped;
    page.schema.routes.push(Route {
        from: "whole".into(),
        to: "stripe".into(),
        planner: "model_scatter".into(),
    });
    let tp = if striped { 8 } else { 4 };
    page.ranks = (0..tp)
        .map(|rank| {
            let mut r = page.ranks[0].clone();
            r.rank = rank;
            if striped {
                r.parts[0].len /= u64::from(tp);
            }
            r
        })
        .collect();
    caps.kv_kinds[1].schema.layout = "sampler".into();
    let receipt = Registration {
        identity: ModelIdentity {
            engine_name: caps.engine_name.clone(),
            build_id: caps.build_id.clone(),
            model_id: caps.model_id.clone(),
            model_revision: "test".into(),
            weights_fingerprint: "weights".into(),
            tokenizer_id: "tokenizer".into(),
            control_tokens_digest: "controls".into(),
            vocab_size: caps.vocab_size,
            numerical_config: "fp".into(),
            active_adapter: None,
            world_size: tp,
            tp_size: tp,
            pp_size: 1,
            synthetic: true,
            prefix_fingerprint: caps.cache_compat.clone(),
            handoff_fingerprint: caps.cache_compat.clone(),
        },
        execution: ExecutionSpec::Step(StepExecutionSpec {
            max_host_verify_width: None,
            scheduling: Default::default(),
            modes: caps.modes.clone(),
            page_tokens: caps.page_tokens,
            max_members: caps.max_seqs,
            max_rows: caps.max_batch_tokens,
            max_tickets: caps.max_queue_depth,
            max_chain_depth: 1,
            device_cursor_resolution: false,
            speculation: SpeculationSupport::None,
            shapes: Vec::new(),
            supports_masked_padding: false,
        }),
        roles: vec![
            ExecutionRole::Generate,
            ExecutionRole::Produce,
            ExecutionRole::Consume,
        ],
        cache: CacheSpec {
            authority: CacheAuthority::Managed,
            observation_feed: false,
            supports_snapshots: false,
            supports_prefix_reuse: true,
            supports_persistence: true,
            supports_replay: true,
            supports_handoff: true,
            tenant_isolation: true,
        },
        backing: BackingOwnership::NodeAllocation,
        movement: MovementSpec {
            kind: MovementKind::Fabric,
            prefix_copy: true,
            live_handoff: true,
            host_store_load: true,
            early_range_copy: true,
        },
        generation: GenerationCapabilities {
            supports_penalties: false,
            supports_min_p: false,
            supports_token_filter: false,
            supports_control_gate: false,
            supports_constraints: vec![],
            max_top_logprobs: 0,
            exact_resume: false,
            rng_algo: "test".into(),
        },
        aux: AuxCapabilities {
            independent_execution: false,
            max_concurrency: 0,
            input_formats: vec![],
            required_components: vec![],
        },
        limits: LocalLimits::default(),
        kv_kinds: caps.kv_kinds.clone(),
        captured_shapes: None,
    };
    let mut request = registration(name, caps, role);
    managed(&mut request).receipt = Some(receipt);
    request
}

fn managed(req: &mut RegisterNodeReq) -> &mut keel_router::wire::ManagedRegistration {
    let ReplicaRegistration::Managed(m) = &mut req.replicas[0] else {
        unreachable!()
    };
    m
}

#[test]
fn registered_prompt_limit_does_not_hide_a_compatible_producer() {
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let mut small = attested("small", ReplicaRole::Prefill, false);
    managed(&mut small)
        .receipt
        .as_mut()
        .unwrap()
        .limits
        .max_prompt_tokens = 4;
    router.register_node(small, None, None).unwrap();
    let large = router
        .register_node(attested("large", ReplicaRole::Prefill, false), None, None)
        .unwrap();
    router
        .register_node(attested("d", ReplicaRole::Decode, true), None, None)
        .unwrap();
    assert!(
        router
            .submit_job(make_job(11, "fast", vec![1; 5], vec![]))
            .accepted
    );
    router.step();
    assert!(router.take_actions().iter().any(|a| matches!(
        a,
        RouterAction::RunPrefill { cmd, .. } if cmd.replica_id == large.replicas[0].replica_id
    )));
}

#[test]
fn receipt_aware_heterogeneous_handoff_resolves_only_attested_direction() {
    use keel_scheduling::placement::{continuation, copy_route};
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let producer = router
        .register_node(attested("p", ReplicaRole::Prefill, false), None, None)
        .unwrap();
    let decoder = router
        .register_node(attested("d", ReplicaRole::Decode, true), None, None)
        .unwrap();
    let p = router
        .cluster()
        .replica(producer.replicas[0].replica_id)
        .unwrap();
    let d = router
        .cluster()
        .replica(decoder.replicas[0].replica_id)
        .unwrap();
    assert_eq!((p.parallelism.tp, d.parallelism.tp), (4, 8));
    assert!(p.execution_edge(d));
    assert!(!d.execution_edge(p));
    assert!(!p.same_handoff_class(d));
    assert!(
        router
            .cluster()
            .can_transfer(p.workspace_regions[0], d.workspace_regions[0])
    );
    assert!(
        !router
            .cluster()
            .can_transfer(d.workspace_regions[0], p.workspace_regions[0])
    );
    let from = p.registration.as_deref().unwrap();
    let to = d.registration.as_deref().unwrap();
    assert!(copy_route(from, to));
    assert!(continuation(from, to));
    let mut alternative = to.clone();
    alternative.identity.pp_size = 2;
    alternative.identity.world_size *= 2;
    assert!(continuation(from, &alternative));
    alternative.kv_kinds[1].schema.layout.clear();
    assert!(!continuation(from, &alternative));
    let mut incompatible = to.clone();
    incompatible.kv_kinds[0].schema.routes.clear();
    assert!(!copy_route(from, &incompatible));
    incompatible = to.clone();
    incompatible.kv_kinds[0].ranks[2].part_ids.clear();
    assert!(!copy_route(from, &incompatible));
    incompatible = to.clone();
    incompatible.generation.rng_algo = "different".into();
    assert!(copy_route(from, &incompatible));
    assert!(!continuation(from, &incompatible));
    assert_eq!(router.cluster_info().routes.len(), 1);
    assert!(
        router
            .submit_job(make_job(11, "fast", vec![1; 5], vec![]))
            .accepted
    );
    router.step();
    assert!(router.take_actions().iter().any(|a| matches!(a,RouterAction::RunPrefill { cmd, .. } if cmd.replica_id == producer.replicas[0].replica_id)));
}

#[test]
fn retained_identity_fences_numerical_collisions_and_malformed_receipts() {
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let mut invalid = attested("bad", ReplicaRole::Decode, true);
    managed(&mut invalid)
        .receipt
        .as_mut()
        .unwrap()
        .identity
        .world_size = 4;
    assert!(router.register_node(invalid, None, None).is_err());
    let mut invalid = attested("bad", ReplicaRole::Decode, true);
    managed(&mut invalid)
        .receipt
        .as_mut()
        .unwrap()
        .identity
        .prefix_fingerprint = "0".repeat(32);
    assert!(router.register_node(invalid, None, None).is_err());
    let mut invalid = attested("bad", ReplicaRole::Prefill, false);
    let mut other = attested("bad2", ReplicaRole::Decode, true);
    managed(&mut other)
        .receipt
        .as_mut()
        .unwrap()
        .identity
        .numerical_config = "other".into();
    invalid.replicas.extend(other.replicas.clone());
    assert!(router.register_node(invalid, None, None).is_err());
    assert_eq!(router.cluster().all_nodes().count(), 0);
    let producer = router
        .register_node(attested("p", ReplicaRole::Prefill, false), None, None)
        .unwrap();
    router.on_node_down(producer.node_id);
    assert!(router.register_node(other, None, None).is_err());
    router
        .register_node(attested("d", ReplicaRole::Decode, true), None, None)
        .unwrap();
}

#[test]
fn role_replacement_and_reattach_replace_the_same_live_handoff_receipt() {
    use keel_router::wire::{AdminReplicaRoleReq, ReplicaReattachedReq, ReplicaRecoveryMode};
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let rep = router
        .register_node(attested("g", ReplicaRole::Hybrid, false), None, None)
        .unwrap();
    let id = rep.replicas[0].replica_id;
    let initial = router.cluster().replica(id).unwrap();
    let mut receipt = initial.registration.as_deref().unwrap().clone();
    let caps = initial.capabilities.clone();
    router
        .request_role_change(AdminReplicaRoleReq {
            restart: true,
            replica_id: id,
            expected_generation: 0,
            role: ReplicaRole::Decode,
            tier: Some(TierId::new("fast")),
        })
        .unwrap();
    router.step();
    let mut ack = router
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::SetReplicaRole(cmd) => Some(cmd),
            _ => None,
        })
        .unwrap();
    receipt.roles = vec![keel_engine_protocol::ExecutionRole::Consume];
    ack.receipt = Some(receipt.clone());
    ack.capabilities = Some(caps.clone());
    router.on_replica_role_applied(&ack);
    let verify = |router: &Router<keel_router::policy::defaults::DefaultRouterPolicy>,
                  expected: &keel_engine_protocol::Registration| {
        let state = router.cluster().replica(id).unwrap();
        assert_eq!(state.role, ReplicaRole::Decode);
        assert_eq!(state.registration.as_deref(), Some(expected));
        assert!(std::ptr::eq(
            router.registration(id).unwrap(),
            state.registration.as_deref().unwrap()
        ));
    };
    verify(&router, &receipt);
    let mut req = ReplicaReattachedReq {
        base_slots_per_kind: vec![],
        active_slots_per_kind: vec![],
        node_id: rep.node_id,
        incarnation: Default::default(),
        assignment_generation: 0,
        replica_id: id,
        replica_epoch: 1,
        mode: ReplicaRecoveryMode::HotReattach,
        retired_region_ids: vec![],
        new_region_exports: vec![],
        slots_per_kind: vec![],
        capabilities: caps,
        receipt: None,
    };
    assert!(router.on_replica_reattached(req.clone()).is_err());
    verify(&router, &receipt);
    receipt.movement.live_handoff = false;
    req.receipt = Some(receipt.clone());
    router.on_replica_reattached(req).unwrap();
    verify(&router, &receipt);
    router.on_replica_role_applied(&ack);
    verify(&router, &receipt);
}

#[test]
fn compiled_handoff_edges_refresh_both_directions_on_class_reuse() {
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let register = |router: &mut Router<keel_router::policy::defaults::DefaultRouterPolicy>,
                    name: &str,
                    role,
                    striped,
                    rng: &str| {
        let mut request = attested(name, role, striped);
        managed(&mut request)
            .receipt
            .as_mut()
            .unwrap()
            .generation
            .rng_algo = rng.into();
        router.register_node(request, None, None).unwrap().node_id
    };
    let first = register(&mut router, "first", ReplicaRole::Prefill, false, "a");
    let second = register(&mut router, "second", ReplicaRole::Prefill, false, "a");
    let d = register(&mut router, "decoder", ReplicaRole::Decode, true, "a");
    router.on_node_down(first);
    assert_eq!(router.cluster_info().routes.len(), 1);
    router.on_node_down(second);
    let new = register(&mut router, "new", ReplicaRole::Prefill, false, "b");
    assert!(router.cluster_info().routes.is_empty());
    router.on_node_down(d);
    let replacement = register(&mut router, "replacement", ReplicaRole::Decode, true, "b");
    assert_eq!(router.cluster_info().routes.len(), 1);
    router.on_node_down(new);
    router.on_node_down(replacement);
    register(&mut router, "inverse", ReplicaRole::Prefill, true, "a");
    register(&mut router, "whole", ReplicaRole::Decode, false, "a");
    assert!(router.cluster_info().routes.is_empty());
}

#[test]
fn prefix_sources_respect_health_and_optional_boundary_coverage() {
    let mut caps = test_caps("test-model", 2);
    caps.kv_kinds[1].coverage = Coverage::Boundary;
    let domain = CacheDomain::of(&caps);
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let mut register = |name| {
        router
            .register_node(
                registration(name, caps.clone(), ReplicaRole::Hybrid),
                None,
                None,
            )
            .unwrap()
            .replicas[0]
            .replica_id
    };
    let source = register("source");
    let target = register("target");
    let other = register("other");
    let keys = [PageKey(10), PageKey(20), PageKey(30)];
    let (cluster, cache) = router.cluster_and_cache_mut();
    let src = cluster.replica(source).unwrap();
    let dst = cluster.replica(target).unwrap().workspace_pool;
    let seed = cache
        .admit(
            cluster,
            &AdmitParams {
                domain: &domain,
                workspace: src.workspace_pool,
                dst_node: src.node_id,
                keys: &keys,
                max_use_pages: 0,
                need_boundary: &[],
                total_pages: 3,
                private_slots: &[(KindId(1), 1)],
                snapshots: None,
                accounted_pages: 0,
            },
            |_, _| None,
        )
        .unwrap();
    cache.seal(seed.lease, keys[0], &[]).unwrap();
    cache
        .seal(seed.lease, keys[1], &[seed.private_slots[0].1])
        .unwrap();
    cache.seal(seed.lease, keys[2], &[]).unwrap();
    cache.release(seed.lease).unwrap();
    router.cluster_mut().replica_mut(other).unwrap().healthy = false;
    for (src_ok, dst_ok, expected) in [
        (true, true, 3),
        (false, true, 0),
        (true, false, 0),
        (true, true, 3),
    ] {
        router.cluster_mut().replica_mut(source).unwrap().healthy = src_ok;
        router.cluster_mut().replica_mut(target).unwrap().healthy = dst_ok;
        let routes = router.cache().prefix_routes(router.cluster());
        assert_eq!(
            routes.reachable_chain_prefix(&domain, dst, &keys, 3),
            expected
        );
        assert_eq!(
            routes.reachable_prefix(&domain, dst, &keys, &[KindId(1)], 3),
            expected.min(2)
        );
        assert_eq!(
            routes.reachable_chain_prefix(&domain, dst, &keys, 2),
            expected.min(2)
        );
        assert_eq!(
            routes.reachable_chain_prefix(&domain, dst, &keys, 3),
            expected
        );
    }
}

#[test]
fn equal_depth_branches_recheck_the_healthy_source_of_each_suffix() {
    const PAGES: u32 = 257;
    const SHARED: u32 = 129;
    let caps = test_caps("test-model", 2);
    let domain = CacheDomain::of(&caps);
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let mut register = |name| {
        let mut request = registration(name, caps.clone(), ReplicaRole::Hybrid);
        managed(&mut request).slots_per_kind[0] = PAGES;
        router.register_node(request, None, None).unwrap().replicas[0].replica_id
    };
    let left = register("left");
    let right = register("right");
    let target = register("target");
    let dst = router.cluster().replica(target).unwrap().workspace_pool;
    let mut branch = |source, token| {
        let mut tokens = vec![1; (PAGES * caps.page_tokens) as usize];
        tokens[(SHARED * caps.page_tokens) as usize] = token;
        let mut job = make_job(1, "fast", tokens, vec![]);
        job.cache_domain = Some(domain.clone());
        job.derive_page_keys().unwrap();
        let (cluster, cache) = router.cluster_and_cache_mut();
        let src = cluster.replica(source).unwrap();
        let seed = cache
            .admit(
                cluster,
                &AdmitParams {
                    domain: &domain,
                    workspace: src.workspace_pool,
                    dst_node: src.node_id,
                    keys: &job.page_keys,
                    max_use_pages: 0,
                    need_boundary: &[],
                    total_pages: PAGES,
                    private_slots: &[],
                    snapshots: None,
                    accounted_pages: 0,
                },
                |_, _| None,
            )
            .unwrap();
        for &key in &job.page_keys {
            cache.seal(seed.lease, key, &[]).unwrap();
        }
        (seed.lease, job.page_keys)
    };
    // Keep both leases live so each source retains its copy of the shared pages.
    let (lease_a, a) = branch(left, 2);
    let (lease_b, b) = branch(right, 3);
    for (l, r, usable_a, usable_b) in [
        (true, false, PAGES, SHARED),
        (false, true, SHARED, PAGES),
        (false, false, 0, 0),
        (true, true, PAGES, PAGES),
    ] {
        router.cluster_mut().replica_mut(left).unwrap().healthy = l;
        router.cluster_mut().replica_mut(right).unwrap().healthy = r;
        let routes = router.cache().prefix_routes(router.cluster());
        for (keys, expected) in [(&a, usable_a), (&b, usable_b), (&a, usable_a)] {
            for depth in [PAGES, PAGES, SHARED, SHARED + 1, PAGES] {
                assert_eq!(
                    routes.reachable_chain_prefix(&domain, dst, keys, depth),
                    expected.min(depth),
                    "left={l}, right={r}, depth={depth}"
                );
            }
        }
    }
    router.cache_mut().release(lease_a).unwrap();
    router.cache_mut().release(lease_b).unwrap();
}

#[path = "evacuation.rs"]
mod evacuation;

fn register_movable(
    r: &mut Router<DefaultRouterPolicy>,
    link: &Link,
    name: &str,
    role: ReplicaRole,
) -> ReplicaId {
    register_with_capacity(r, link, name, role, 64)
}

fn register_with_capacity(
    r: &mut Router<DefaultRouterPolicy>,
    link: &Link,
    name: &str,
    role: ReplicaRole,
    count: u32,
) -> ReplicaId {
    let mut req = attested(name, role, false);
    let spec = managed(&mut req);
    spec.capabilities
        .features
        .push(keel_router::wire::ELASTIC_MOVE_V2.into());
    spec.capabilities.max_seqs = count;
    spec.slots_per_kind.fill(count * 8);
    let receipt = spec.receipt.as_mut().unwrap();
    receipt.generation.exact_resume = true;
    receipt.limits.max_active_requests = count;
    let keel_engine_protocol::ExecutionSpec::Step(step) = &mut receipt.execution else {
        unreachable!()
    };
    step.max_members = count;
    let endpoint = link.endpoint(name, Default::default()).unwrap();
    r.register_node(req, None, Some(endpoint.addr()))
        .unwrap()
        .replicas[0]
        .replica_id
}

fn busy_producer(
    r: &mut Router<DefaultRouterPolicy>,
    link: &Link,
    count: u64,
) -> (ReplicaId, Vec<RouterAction>) {
    let p = register_movable(r, link, "p", ReplicaRole::Prefill);
    register_movable(r, link, "d", ReplicaRole::Decode);
    for id in 1..=count {
        assert!(
            r.submit_job(make_job(id, "fast", vec![id as u32; 5], vec![id.into()]))
                .accepted
        );
    }
    let mut jobs = Vec::new();
    for _ in 0..count {
        r.step();
        jobs.extend(r.take_actions());
        if jobs.len() == count as usize {
            break;
        }
    }
    assert_eq!(jobs.len(), count as usize);
    (p, jobs)
}

fn change_to_decode(router: &mut Router<DefaultRouterPolicy>, link: &Link, p: ReplicaId) {
    use keel_router::wire::AdminReplicaRoleReq;
    register_movable(router, link, "peer", ReplicaRole::Prefill);
    router
        .request_role_change(AdminReplicaRoleReq {
            replica_id: p,
            expected_generation: 0,
            restart: false,
            role: ReplicaRole::Decode,
            tier: Some(TierId::new("fast")),
        })
        .unwrap();
}

#[test]
fn mixed_tp4_cut_rejection_does_not_wait_for_or_cancel_other_owners() {
    use keel_router::wire::{MoveCommand, MoveReceipt};
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let link = Link::new(Default::default()).unwrap();
    let (p, jobs) = busy_producer(&mut router, &link, 3);
    let RouterAction::RunPrefill { cmd, .. } = &jobs[0] else {
        panic!("missing prompt")
    };
    router.on_prefill_lead_trigger(PrefillLeadTriggerMsg {
        req_id: cmd.job.req_id,
        replica_id: p,
        prefill_lease: cmd.lease,
        computed_tokens: 4,
        remaining_tokens: 1,
        ready_full_pages: 1,
        remaining_steps_est: 1,
    });
    assert!(
        router
            .take_actions()
            .iter()
            .any(|action| matches!(action, RouterAction::PrepareDecode { .. }))
    );
    change_to_decode(&mut router, &link, p);
    let keys: Vec<_> = router
        .take_actions()
        .into_iter()
        .filter_map(|action| {
            let RouterAction::Elastic(cmd) = action else {
                return None;
            };
            let MoveCommand::Reserve(req) = *cmd else {
                return None;
            };
            assert!(req.direct);
            Some(req.key)
        })
        .collect();
    assert_eq!(keys.len(), 2);
    assert!(keys.iter().all(|k| k.req != cmd.job.req_id));
    router.on_move_receipt(MoveReceipt::Reserved(keys[1]));
    let commands = router.take_actions();
    assert!(
        matches!(&commands[..], [RouterAction::Elastic(cmd)] if matches!(cmd.as_ref(), MoveCommand::Freeze(req) if req.key==keys[1]))
    );
    router.on_move_receipt(MoveReceipt::Rejected(keys[0]));
    router.on_move_receipt(MoveReceipt::Reserved(keys[0]));
    assert_eq!(router.moving_requests(), 1);
    router.on_move_receipt(MoveReceipt::Thawed(keys[1]));
    assert_eq!(router.moving_requests(), 0);
    assert_eq!(router.cache().live_lease_count(), 4);
    assert_eq!(router.active_count(), 3);
}

#[test]
fn metadata_only_direct_moves_rotate_through_a_single_credit() {
    use keel_router::wire::{MoveCommand, MoveReceipt};

    for limit in [1, 32] {
        let mut router = Router::new(default_policy(), RouterConfig::default());
        router.set_resource_policy(Narrow(limit));
        let link = Link::new(Default::default()).unwrap();
        let (p, _) = busy_producer(&mut router, &link, 41);
        change_to_decode(&mut router, &link, p);
        let mut rejected = HashSet::new();
        let end = std::time::Instant::now() + Duration::from_secs(3);
        while rejected.len() < 41 {
            assert!(std::time::Instant::now() < end, "starved a later owner");
            for action in router.take_actions() {
                if let RouterAction::Elastic(cmd) = action
                    && let MoveCommand::Reserve(req) = *cmd
                {
                    assert!(req.direct);
                    assert!(req.reservation <= 1 << 20);
                    assert_eq!(router.moving_requests(), 1);
                    assert!(rejected.insert(req.key.req));
                    router.on_move_receipt(MoveReceipt::Rejected(req.key));
                }
            }
            if rejected.len() == 41 {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
            router.step();
        }
        assert_eq!(router.cache().live_lease_count(), 41);
        assert_eq!(router.moving_requests(), 0);
    }
}

use keel_router::resource::{MoveLimits, ResourcePlan, ResourcePolicy, ResourceView};
struct Narrow(u32);
impl ResourcePolicy for Narrow {
    fn plan(&mut self, _: &ResourceView<'_>) -> ResourcePlan {
        ResourcePlan::default()
    }
    fn move_limits(&self) -> Option<MoveLimits> {
        Some(MoveLimits {
            requests: self.0,
            bytes: 1 << 20,
            ..Default::default()
        })
    }
}

#[test]
fn active_prompt_outlives_queue_timer_and_keeps_direct_grant_on_import_rejection() {
    use keel_router::wire::{FreezeMoveDone, MoveCommand, MoveReceipt};
    let queue_timeout = Duration::from_millis(200);
    let mut router = Router::new(
        default_policy(),
        RouterConfig {
            queue_timeout,
            ..Default::default()
        },
    );
    router.set_resource_policy(Narrow(1));
    let link = Link::new(Default::default()).unwrap();
    let (p, jobs) = busy_producer(&mut router, &link, 1);
    let RouterAction::RunPrefill { cmd, .. } = &jobs[0] else {
        panic!("missing prefill")
    };
    std::thread::sleep(queue_timeout);
    change_to_decode(&mut router, &link, p);
    let actions = router.take_actions();
    let [RouterAction::Elastic(reserve)] = actions.as_slice() else {
        panic!("running prompt cannot expire in queue")
    };
    let MoveCommand::Reserve(req) = reserve.as_ref() else {
        panic!("missing reservation")
    };
    assert!(req.direct);
    let key = req.key;
    router.on_move_receipt(MoveReceipt::Reserved(key));
    router.take_actions();
    router.on_move_receipt(MoveReceipt::Frozen(FreezeMoveDone {
        key,
        cut: keel_engine_protocol::elastic::CutSummary {
            prompt_len: 5,
            generated_count: 0,
            kv_cursor: 0,
            protected_end: 0,
            pending_sample: None,
            phase: keel_engine_protocol::CutPhase::Prompt,
            state_digest: [7; 32],
        },
        directive: cmd.directive,
        digest: [1; 32],
        sealed_seq: None,
        descriptor: vec![1],
        payload_digest: [2; 32],
        payload_bytes: 4,
        bytes: 4,
        direct: vec![],
    }));
    let actions = router.take_actions();
    let [RouterAction::Elastic(first)] = actions.as_slice() else {
        panic!("missing first import")
    };
    let MoveCommand::Import(first) = first.as_ref() else {
        panic!()
    };
    assert_eq!(first.private_slots.len(), 1);
    let sibling = register_movable(&mut router, &link, "sibling", ReplicaRole::Prefill);
    router.on_move_receipt(MoveReceipt::Rejected(first.key));
    assert_eq!(router.parked_requests(), 0);
    assert_eq!(router.cache().live_lease_count(), 1);
    router.step();
    let actions = router.take_actions();
    let [RouterAction::Elastic(second)] = actions.as_slice() else {
        panic!("missing next import")
    };
    let MoveCommand::Import(second) = second.as_ref() else {
        panic!()
    };
    assert_eq!(second.key.replica, sibling);
    assert_eq!(second.key.owner_epoch, first.key.owner_epoch);
    assert_ne!(second.key.lease, first.key.lease);
    router.on_move_receipt(MoveReceipt::Rejected(first.key));
    assert_eq!(router.cache().live_lease_count(), 2);
    router.cancel_job(key.req);
    assert_eq!(router.cache().live_lease_count(), 2);
    router.on_move_receipt(MoveReceipt::Aborted(second.key));
    assert_eq!(router.moving_requests(), 0);
    assert_eq!(router.cache().live_lease_count(), 1);
}

#[test]
fn draining_producer_keeps_pending_leads_out_of_early_binding_under_credit_pressure() {
    let mut router = Router::new(default_policy(), RouterConfig::default());
    router.set_resource_policy(Narrow(1));
    let link = Link::new(Default::default()).unwrap();
    let (p, jobs) = busy_producer(&mut router, &link, 3);
    change_to_decode(&mut router, &link, p);
    assert_eq!(router.moving_requests(), 1);
    router.take_actions();
    for action in jobs {
        let RouterAction::RunPrefill { cmd, .. } = action else {
            panic!("missing prompt")
        };
        router.on_prefill_lead_trigger(PrefillLeadTriggerMsg {
            req_id: cmd.job.req_id,
            replica_id: p,
            prefill_lease: cmd.lease,
            computed_tokens: 4,
            remaining_tokens: 1,
            ready_full_pages: 1,
            remaining_steps_est: 1,
        });
    }
    router.step();
    let actions = router.take_actions();
    assert!(!actions.iter().any(|a| matches!(
        a,
        RouterAction::PrepareDecode { .. } | RouterAction::BindDecodeTarget { .. }
    )));
}

#[test]
fn producer_rechecks_bound_prompts_after_an_import_route_appears() {
    use keel_router::wire::AdminReplicaRoleReq;
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let link = Link::new(Default::default()).unwrap();
    let (p, jobs) = busy_producer(&mut router, &link, 12);
    for action in jobs {
        let RouterAction::RunPrefill { cmd, .. } = action else {
            panic!("missing prompt")
        };
        router.on_prefill_lead_trigger(PrefillLeadTriggerMsg {
            req_id: cmd.job.req_id,
            replica_id: p,
            prefill_lease: cmd.lease,
            computed_tokens: 4,
            remaining_tokens: 1,
            ready_full_pages: 1,
            remaining_steps_est: 1,
        });
    }
    assert_eq!(
        router
            .take_actions()
            .iter()
            .filter(|a| matches!(a, RouterAction::PrepareDecode { .. }))
            .count(),
        12
    );
    router
        .request_role_change(AdminReplicaRoleReq {
            replica_id: p,
            expected_generation: 0,
            restart: false,
            role: ReplicaRole::Decode,
            tier: Some(TierId::new("fast")),
        })
        .unwrap();
    assert!(router.take_actions().is_empty());
    register_movable(&mut router, &link, "peer", ReplicaRole::Prefill);
    let until = std::time::Instant::now() + Duration::from_secs(2);
    let mut releases = HashSet::new();
    while releases.len() < 12 {
        assert!(
            std::time::Instant::now() < until,
            "missed release after route recovery"
        );
        router.step();
        let actions = router.take_actions();
        assert!(actions.len() <= 8);
        for action in actions {
            let RouterAction::ReleaseDecodeTarget { cmd, .. } = action else {
                panic!("unexpected action")
            };
            assert!(releases.insert(cmd.req_id));
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(router.cache().live_lease_count(), 24);
    assert_eq!(router.moving_requests(), 0);
}

#[test]
fn consecutive_role_changes_can_move_a_stalled_prompt_at_the_same_committed_cursor() {
    use keel_router::wire::{
        AdminReplicaRoleReq, FinishLeaseMsg, FreezeMoveDone, ImportMoveDone, MoveCommand,
        MoveReceipt,
    };
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let link = Link::new(Default::default()).unwrap();
    let (mut p, jobs) = busy_producer(&mut router, &link, 1);
    let RouterAction::RunPrefill { cmd, .. } = &jobs[0] else {
        panic!()
    };
    for (epoch, name) in [(1, "peer"), (2, "spare")] {
        let alternative = register_movable(&mut router, &link, name, ReplicaRole::Prefill);
        router
            .request_role_change(AdminReplicaRoleReq {
                replica_id: p,
                expected_generation: 0,
                restart: false,
                role: ReplicaRole::Decode,
                tier: Some(TierId::new("fast")),
            })
            .unwrap();
        let actions = router.take_actions();
        let [RouterAction::Elastic(reserve)] = actions.as_slice() else {
            panic!()
        };
        let MoveCommand::Reserve(req) = reserve.as_ref() else {
            panic!()
        };
        assert_eq!(req.key.owner_epoch, epoch);
        assert_eq!(req.min_cursor, if epoch == 1 { 0 } else { 3 });
        let key = req.key;
        router.on_move_receipt(MoveReceipt::Reserved(key));
        router.take_actions();
        let digest = [epoch as u8; 32];
        router.on_move_receipt(MoveReceipt::Frozen(FreezeMoveDone {
            key,
            cut: keel_engine_protocol::elastic::CutSummary {
                prompt_len: 5,
                generated_count: 0,
                kv_cursor: 3,
                protected_end: 0,
                pending_sample: None,
                phase: keel_engine_protocol::CutPhase::Prompt,
                state_digest: [7; 32],
            },
            directive: cmd.directive,
            digest,
            sealed_seq: None,
            descriptor: vec![1],
            payload_digest: [2; 32],
            payload_bytes: 4,
            bytes: 4,
            direct: vec![],
        }));
        let actions = router.take_actions();
        let [RouterAction::Elastic(import)] = actions.as_slice() else {
            panic!()
        };
        let MoveCommand::Import(import) = import.as_ref() else {
            panic!()
        };
        assert_eq!(import.key.replica, alternative);
        let ready = ImportMoveDone {
            key: import.key,
            digest,
        };
        router.on_move_receipt(MoveReceipt::Ready(ready));
        router.take_actions();
        router.on_move_receipt(MoveReceipt::Activated(ready));
        router.on_finish_lease(FinishLeaseMsg {
            req_id: key.req,
            lease: key.lease,
            outputs: 0,
            output_keys: vec![],
            error: None,
            physical_depth: 0,
            confirmed_tokens: 0,
        });
        router.step();
        let actions = router.take_actions();
        let change = actions
            .iter()
            .find_map(|a| match a {
                RouterAction::SetReplicaRole(c) if c.replica_id == p => Some(c),
                _ => None,
            })
            .expect("producer should switch before the prompt completes");
        router.on_replica_role_applied(change);
        assert_eq!(router.cache().live_lease_count(), 1);
        assert_eq!(router.active_count(), 1);
        p = alternative;
    }
}
