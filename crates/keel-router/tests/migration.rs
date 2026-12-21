//! Exercise a source and two destinations sharing the same pooled tier.
use keel_engine_protocol::{
    Capabilities, Coverage, ExecMode, KindId, KvKindSpec, KvLayout, KvRankSpec, PROTOCOL_VERSION,
    PartSpec,
};
use keel_router::wire::{
    HostPoolRegistration, ReclaimDoneMsg, RegisterNodeReq, ReplicaRegistration,
};
use keel_router::{
    AdmitParams, CacheDomain, CacheTier, KvMigrationSpec, NodeId, PageKey, PoolId, RegionId,
    ReplicaRole, Router, RouterAction, RouterConfig, StorageScope, defaults, ids::MigrationMode,
};

fn test_caps(model_id: &str, max_seqs: u32) -> Capabilities {
    Capabilities {
        scheduling: Default::default(),
        replay: None,
        protocol_version: PROTOCOL_VERSION,
        engine_name: "test-engine".into(),
        build_id: "test".into(),
        model_id: model_id.into(),
        cache_compat: format!("{:032x}", 0x1234u128),
        page_tokens: 16,
        vocab_size: 32000,
        max_seqs,
        max_batch_tokens: 512,
        max_queue_depth: 4,
        modes: vec![ExecMode::Prefill, ExecMode::Decode, ExecMode::Mixed],
        features: Vec::new(),
        kv_kinds: vec![KvKindSpec {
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
        }],
        buckets: Vec::new(),
        extensions: serde_json::Value::Null,
    }
}
type TestRouter = Router<defaults::DefaultRouterPolicy>;
struct Fixture {
    router: TestRouter,
    source: NodeId,
    target: NodeId,
    gpu: PoolId,
    host: PoolId,
    target_region: RegionId,
    spec: KvMigrationSpec,
}

fn fixture() -> Fixture {
    let mut router = Router::new(defaults::default_policy(), RouterConfig::default());
    let caps = test_caps("migration", 4);
    let domain = CacheDomain::from_capabilities(&caps);
    let [source, _, target] = ["source", "other", "target"].map(|name| {
        let host = HostPoolRegistration {
            tier: CacheTier::HostPool,
            domain: domain.clone(),
            slots_per_kind: vec![(KindId(0), 4)],
            exports: vec![],
            handoff_staging_slots: 0,
            staging_exports: vec![],
            scope: StorageScope::Local,
        };
        let replica = ReplicaRegistration::Managed(keel_router::wire::ManagedRegistration {
            base_slots_per_kind: vec![],
            active_slots_per_kind: vec![],
            receipt: None,
            role: ReplicaRole::Prefill,
            tier: None,
            ep_name: "p".into(),
            capabilities: caps.clone(),
            slots_per_kind: vec![4],
            exports: vec![],
        });
        router
            .register_node(
                RegisterNodeReq {
                    proc_name: name.into(),
                    control_ep: "node".into(),
                    link_addr: None,
                    transport_peer_addr: format!("loopback:{name}"),
                    host_mem_bytes: 4096,
                    preprocess: None,
                    host_pools: if name == "source" { vec![] } else { vec![host] },
                    frontier_pools: Vec::new(),
                    replicas: if name == "source" {
                        vec![replica]
                    } else {
                        vec![]
                    },
                    node_id: None,
                    incarnation: Default::default(),
                    assignment_generation: 0,
                },
                None,
                None,
            )
            .unwrap()
    });
    let gpu = source.replicas[0].workspace().unwrap().workspace_pool;
    let (cluster, cache) = router.cluster_and_cache_mut();
    let keys = [PageKey(1), PageKey(2), PageKey(3)];
    let grant = cache
        .admit(
            cluster,
            &AdmitParams {
                domain: &domain,
                workspace: gpu,
                dst_node: source.node_id,
                keys: &keys,
                max_use_pages: 0,
                need_boundary: &[],
                total_pages: 3,
                private_slots: &[],
                snapshots: None,
                accounted_pages: 0,
            },
            |_, _| None,
        )
        .unwrap();
    for k in keys {
        cache.seal(grant.lease, k, &[]).unwrap();
    }
    cache.release(grant.lease).unwrap();
    let host = target.host_pools[0].0;
    let target_region = target.host_pools[0].1[0].1;
    let spec = KvMigrationSpec {
        mode: MigrationMode::Copy,
        source_replica: Some(source.replicas[0].replica_id),
        target_node: Some(target.node_id),
        target_pool: Some(host),
        max_batch_bytes: Some(1024),
        max_in_flight_bytes: Some(2048),
        ..Default::default()
    };
    Fixture {
        router,
        source: source.node_id,
        target: target.node_id,
        gpu,
        host,
        target_region,
        spec,
    }
}

fn complete(router: &mut TestRouter, target: RegionId) -> usize {
    let actions = router.take_actions();
    complete_sent(router, target, actions)
}

fn complete_sent(router: &mut TestRouter, target: RegionId, actions: Vec<RouterAction>) -> usize {
    let mut count = 0;
    for action in actions {
        if let RouterAction::ReclaimMove { cmd, .. } = action {
            assert_eq!(cmd.copies.len(), 1);
            assert_eq!(cmd.copies[0].dst.region, target);
            router.on_reclaim_done(ReclaimDoneMsg {
                ticket: cmd.ticket,
                ok: true,
            });
            count += 1;
        }
    }
    count
}

#[test]
fn preview_copy_and_zero_transfer_move_match_the_explicit_node() {
    let Fixture {
        mut router,
        source,
        spec,
        target_region,
        gpu,
        host,
        ..
    } = fixture();
    let preview = router.preview_migration(source, &spec).unwrap();
    assert_eq!(preview.estimated_bytes, Some(3072));
    assert_eq!(preview.regions[0].available_slots, 4);
    assert_eq!(router.cache().pool_available_min(host), Some(8));

    let progress = router.start_kv_migration(source, spec.clone()).unwrap();
    assert_eq!(progress.in_flight_bytes, 2048);
    assert_eq!(complete(&mut router, target_region), 2);
    assert_eq!(complete(&mut router, target_region), 1);
    let status = router.kv_migration_progress(source).unwrap();
    assert!(!status.active);
    assert_eq!(status.bytes_completed, 3072);
    assert_eq!(router.cache().pool_available_min(gpu), Some(1));

    let moved = router
        .start_kv_migration(
            source,
            KvMigrationSpec {
                mode: MigrationMode::Move,
                ..spec
            },
        )
        .unwrap();
    assert_eq!(moved.dropped_dedup, 3);
    assert_eq!(moved.bytes_scheduled, 0);
    assert_eq!(router.cache().pool_available_min(gpu), Some(4));
    assert_eq!(router.cache().pool_available_min(host), Some(5));
}

#[test]
fn cancellation_stops_issuance_but_retires_delivered_transfers() {
    let Fixture {
        mut router,
        source,
        spec,
        target_region,
        ..
    } = fixture();
    router.start_kv_migration(source, spec.clone()).unwrap();
    let actions = router.take_actions();
    assert!(router.cancel_kv_migration(source));
    assert!(router.start_kv_migration(source, spec).is_err());
    assert_eq!(complete_sent(&mut router, target_region, actions), 2);
    let status = router.kv_migration_progress(source).unwrap();
    assert!(status.cancelled);
    assert_eq!(status.moves_completed, 2);
    assert_eq!(status.in_flight_bytes, 0);
    assert_eq!(complete(&mut router, target_region), 0);
}

#[test]
fn cancelled_administrative_copies_do_not_throttle_pool_reclaim() {
    let Fixture {
        mut router,
        source,
        spec,
        gpu,
        ..
    } = fixture();
    router.start_kv_migration(source, spec).unwrap();
    let actions = router.take_actions();
    assert!(router.cancel_kv_migration(source));
    for action in actions {
        if let RouterAction::ReclaimMove { cmd, .. } = action {
            router.on_reclaim_done(ReclaimDoneMsg {
                ticket: cmd.ticket,
                ok: false,
            });
        }
    }
    assert_eq!(
        router.kv_migration_progress(source).unwrap().moves_failed,
        2
    );
    let plan = keel_router::ReclaimPlan {
        pool: gpu,
        kind: KindId(0),
        target_free: 4,
        max_nodes: 8,
    };
    let out = router.drive_reclaim_chain(plan, 0);
    assert!(!out.batches.is_empty());
    for batch in out.batches {
        router.on_reclaim_done(ReclaimDoneMsg {
            ticket: batch.ticket,
            ok: true,
        });
    }
    assert_eq!(router.cache().pool_available_min(gpu), Some(4));
}

#[test]
fn destination_loss_invalidates_success_receipts() {
    let Fixture {
        mut router,
        source,
        target,
        spec,
        target_region,
        gpu,
        ..
    } = fixture();
    router
        .start_kv_migration(
            source,
            KvMigrationSpec {
                mode: MigrationMode::Move,
                ..spec
            },
        )
        .unwrap();
    let actions = router.take_actions();
    router.on_node_down(target);
    assert_eq!(complete_sent(&mut router, target_region, actions), 2);
    let status = router.kv_migration_progress(source).unwrap();
    assert_eq!(status.moves_completed, 0);
    assert_eq!(status.moves_failed, 2);
    assert_eq!(router.cache().pool_available_min(gpu), Some(1));
}

#[test]
fn impossible_selector_and_budget_fail_before_cordoning() {
    let Fixture {
        mut router,
        source,
        spec,
        ..
    } = fixture();
    for invalid in [
        KvMigrationSpec {
            target_node: Some(source),
            ..spec.clone()
        },
        KvMigrationSpec {
            max_batch_bytes: Some(1023),
            ..spec.clone()
        },
        KvMigrationSpec {
            source_region: Some(RegionId(u32::MAX)),
            ..spec.clone()
        },
    ] {
        assert!(
            router
                .start_kv_migration(
                    source,
                    KvMigrationSpec {
                        mode: MigrationMode::Evacuate,
                        ..invalid
                    }
                )
                .is_err()
        );
    }
    assert!(router.kv_migration_progress(source).is_none());
    assert!(
        router
            .cluster()
            .node(source)
            .unwrap()
            .region_ids
            .iter()
            .all(|&r| !router.cache().is_region_draining(r))
    );
}

#[test]
fn slow_copy_defers_subsequent_batches_and_cancellation_releases_the_wait() {
    let Fixture {
        mut router,
        source,
        spec,
        target_region,
        ..
    } = fixture();
    let status = router
        .start_kv_migration(
            source,
            KvMigrationSpec {
                bandwidth_bytes_per_sec: Some(1),
                ..spec
            },
        )
        .unwrap();
    assert_eq!(status.moves_scheduled, 1);
    assert_eq!(complete(&mut router, target_region), 1);
    router.step();
    assert_eq!(complete(&mut router, target_region), 0);
    assert!(router.cancel_kv_migration(source));
    let status = router.kv_migration_progress(source).unwrap();
    assert!(!status.active);
    assert_eq!(status.moves_completed, 1);
}

#[test]
fn migration_policy_cannot_bypass_the_declared_target() {
    struct WrongPool;
    impl keel_router::migration::CacheMigrationPolicy for WrongPool {
        fn select(&self, view: &keel_router::migration::MigrationTargetView<'_>) -> Option<PoolId> {
            assert_eq!(view.candidates.len(), 1);
            Some(PoolId(u32::MAX))
        }
    }
    let Fixture {
        router,
        source,
        spec,
        ..
    } = fixture();
    let mut router = router.with_cache_migration_policy(WrongPool);
    let preview = router.preview_migration(source, &spec).unwrap();
    assert_eq!(preview.missing_target_slots, 3);
    let status = router.start_kv_migration(source, spec).unwrap();
    assert_eq!(status.moves_scheduled, 0);
    assert_eq!(status.skipped_no_target, 1);
    assert!(status.blocked_reason.is_some());
}

#[test]
fn delivered_move_failure_readvertises_the_destination_once() {
    let Fixture {
        mut router,
        source,
        target,
        target_region,
        mut spec,
        ..
    } = fixture();
    let export = keel_router::RegionExport {
        mapping_generation: 1,
        incarnation: router.cluster().node(target).unwrap().incarnation.0,
        generation: 1,
        region: target_region,
        node: target,
        kind: KindId(0),
        rank: 0,
        slots: 4,
        parts: vec![keel_router::PartWire {
            base: 0,
            stride: 1024,
            len: 1024,
        }],
        sharding: vec![],
        transport_desc: vec![1],
    };
    router
        .cluster_mut()
        .set_region_exports(target_region, vec![export.clone()]);
    spec.max_in_flight_bytes = Some(1024);
    spec.max_in_flight_batches = 1;
    router.start_kv_migration(source, spec).unwrap();
    let next = |router: &mut TestRouter| {
        router
            .take_actions()
            .into_iter()
            .find_map(|a| match a {
                RouterAction::ReclaimMove { cmd, .. } => Some(cmd),
                _ => None,
            })
            .expect("next delivered copy")
    };
    let first = next(&mut router);
    assert_eq!(first.region_exports, std::slice::from_ref(&export));
    router.on_reclaim_done(ReclaimDoneMsg {
        ticket: first.ticket,
        ok: false,
    });
    let second = next(&mut router);
    assert_eq!(second.region_exports, [export]);
    assert_eq!(second.peer_addrs, [(target, "loopback:target".to_owned())]);
    // A duplicate receipt cannot discard the second copy's announcement.
    router.on_reclaim_done(ReclaimDoneMsg {
        ticket: first.ticket,
        ok: false,
    });
    router.on_reclaim_done(ReclaimDoneMsg {
        ticket: second.ticket,
        ok: true,
    });
    let third = next(&mut router);
    assert!(third.region_exports.is_empty());
    assert!(third.peer_addrs.is_empty());
    router.on_reclaim_done(ReclaimDoneMsg {
        ticket: third.ticket,
        ok: true,
    });
}
