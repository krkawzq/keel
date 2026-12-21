//! Exercise cache control calls through real endpoints, including lost announcements.
use keel_link::{
    Addr, CallOpts, Endpoint, EndpointOpts, Incoming, Link, LinkConfig, Method, Value,
};
use keel_router::policy::defaults::{DefaultRouterPolicy, default_policy};
use keel_router::wire::*;
use keel_router::{Router, RouterConfig, RouterEndpoint};

type Service = RouterEndpoint<DefaultRouterPolicy>;
fn env() -> (Service, Endpoint, Endpoint) {
    env_with_config(RouterConfig::default())
}

fn env_with_config(config: RouterConfig) -> (Service, Endpoint, Endpoint) {
    let link = Link::new(LinkConfig {
        name: "local".into(),
        ..Default::default()
    })
    .unwrap();
    let ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let a = link.endpoint("a", EndpointOpts::default()).unwrap();
    let b = link.endpoint("b", EndpointOpts::default()).unwrap();
    (
        RouterEndpoint::new(Router::new(default_policy(), config), link, ep),
        a,
        b,
    )
}
fn call<Q: Value, R: Value>(svc: &mut Service, ep: &mut Endpoint, m: &Method<Q, R>, q: Q) -> R {
    let target: Addr = svc.endpoint().addr();
    let id = ep.call(target, m, q, CallOpts::default()).unwrap();
    svc.poll();
    while let Some(ev) = ep.poll() {
        if let Incoming::Reply { call, result } = ev {
            assert_eq!(call, id);
            return result.unwrap().take(m).unwrap();
        }
    }
    panic!("missing cache RPC reply");
}
fn register(
    svc: &mut Service,
    ep: &mut Endpoint,
    name: &str,
    arena_epoch: u64,
) -> ChunkRegisterReply {
    call(
        svc,
        ep,
        &CHUNK_REGISTER,
        ChunkRegisterReq {
            arena_epoch,
            peer: ChunkPeerWire {
                proc_name: name.into(),
                ep_name: name.into(),
                link_addr: None,
                fabric_addr: format!("loopback:{name}"),
                arena_desc: vec![1, 2],
                capacity_bytes: 1 << 24,
                free_bytes: 1 << 24,
            },
        },
    )
}
fn request(id: WorkerIdentity, report_seq: u64) -> ChunkSyncRequest {
    ChunkSyncRequest {
        identity: id,
        drain_epoch: 1,
        report_seq,
        ..Default::default()
    }
}
fn put(key: ChunkKey, generation: u64) -> ChunkMutation {
    ChunkMutation::Publish {
        key,
        generation,
        offset: generation * 256,
        len: 128,
        expected: None,
        source_drain_epoch: 0,
    }
}

#[test]
fn local_unregister_detaches_even_after_the_worker_exits() {
    let (mut svc, mut worker, _) = env();
    let identity = register(&mut svc, &mut worker, "a", 1).identity;
    let key = [7; 16];
    let mut sync = request(identity, 1);
    sync.mutations.push(put(key, 1));
    call(&mut svc, &mut worker, &CHUNK_SYNC, sync);
    assert!(svc.chunk_directory().location(&key).is_some());
    worker
        .call(
            svc.endpoint().addr(),
            &CHUNK_UNREGISTER,
            identity,
            CallOpts::default(),
        )
        .unwrap();
    drop(worker);
    svc.poll();
    assert!(svc.chunk_directory().location(&key).is_none());
}

#[test]
fn retries_are_idempotent_and_old_arena_and_stale_reader_are_fenced() {
    let (mut svc, mut a, mut b) = env();
    let first = register(&mut svc, &mut a, "a", 1).identity;
    let peer = register(&mut svc, &mut b, "b", 1).identity;
    let key = [2; 16];
    let mut msg = request(first, 1);
    msg.mutations.push(put(key, 1));
    let ack = call(&mut svc, &mut a, &CHUNK_SYNC, msg.clone());
    assert_eq!(ack.ack_report_seq, 1);
    let loc = svc.chunk_directory().location(&key).unwrap();
    let retry = call(&mut svc, &mut a, &CHUNK_SYNC, msg.clone());
    assert_eq!(ack, retry);
    let duplicate = ChunkSyncRequest {
        mutations: vec![put(key, 1)],
        ..request(peer, 1)
    };
    call(&mut svc, &mut b, &CHUNK_SYNC, duplicate);
    assert_eq!(svc.chunk_directory().location(&key), Some(loc));
    msg.report_seq = 2;
    msg.mutations = vec![put(key, 2), ChunkMutation::Evict { key, generation: 1 }];
    call(&mut svc, &mut a, &CHUNK_SYNC, msg.clone());
    let stale = ChunkSyncRequest {
        stale: vec![(key, loc)],
        ..request(peer, 2)
    };
    call(&mut svc, &mut b, &CHUNK_SYNC, stale);
    assert_eq!(svc.chunk_directory().location(&key).unwrap().generation, 2);
    let impostor = call(&mut svc, &mut b, &CHUNK_SYNC, msg.clone());
    assert_eq!(impostor.action, SyncAction::ReRegister);
    let next = register(&mut svc, &mut a, "a", 2).identity;
    assert_ne!(first, next);
    assert_eq!(
        register(&mut svc, &mut a, "a", 1).action,
        SyncAction::Fenced
    );
    assert_eq!(
        call(&mut svc, &mut a, &CHUNK_SYNC, msg).action,
        SyncAction::ReRegister
    );
    assert!(svc.chunk_directory().is_empty());
    assert!(!call(&mut svc, &mut a, &CHUNK_UNREGISTER, first));
    let mut msg = request(next, 2);
    msg.mutations.push(put(key, 3));
    let gap = call(&mut svc, &mut a, &CHUNK_SYNC, msg);
    assert_eq!(gap.action, SyncAction::ReRegister);
    assert_eq!(gap.ack_report_seq, 0);
}

#[test]
fn paged_inventory_and_snapshot_replay_survive_concurrent_replacement() {
    let (mut svc, mut a, mut b) = env();
    let owner = register(&mut svc, &mut a, "a", 9).identity;
    let reader = register(&mut svc, &mut b, "b", 4).identity;
    let key = |i: u32| (i as u128).to_be_bytes();
    let mut p = request(owner, 1);
    p.inventory = Inventory::Begin;
    p.mutations = (0..2048).map(|i| put(key(i), u64::from(i) + 1)).collect();
    let r = call(&mut svc, &mut a, &CHUNK_SYNC, p);
    assert!(r.has_more);
    let mut p = request(owner, 2);
    p.inventory = Inventory::End;
    p.mutations.push(put(key(2048), 2049));
    call(&mut svc, &mut a, &CHUNK_SYNC, p);
    let snap = call(
        &mut svc,
        &mut b,
        &CHUNK_SNAPSHOT,
        ChunkSnapshotReq {
            identity: reader,
            ..Default::default()
        },
    );
    assert_eq!(snap.entries.len(), 2048);
    assert_eq!(snap.peers.len(), 2);
    let mut delta = request(owner, 3);
    delta.mutations = vec![put(key(0), 4000), put(key(2048), 4001)];
    call(&mut svc, &mut a, &CHUNK_SYNC, delta);
    let second = call(
        &mut svc,
        &mut b,
        &CHUNK_SNAPSHOT,
        ChunkSnapshotReq {
            identity: reader,
            base_revision: Some(snap.base_revision),
            after: snap.next,
        },
    );
    assert!(second.next.is_none());
    assert_eq!(second.entries.len(), 1);
    let mut sync = request(reader, 1);
    sync.applied_revision = snap.base_revision;
    let replay = call(&mut svc, &mut b, &CHUNK_SYNC, sync);
    assert_eq!(replay.changes.len(), 2);
    assert_eq!(replay.from_revision, snap.base_revision);
    assert_eq!(replay.to_revision, snap.base_revision + 2);
    // An incomplete rescan cannot remove the other entries.
    let mut scan = request(owner, 4);
    scan.inventory = Inventory::Begin;
    scan.mutations = vec![put(key(0), 4000)];
    call(&mut svc, &mut a, &CHUNK_SYNC, scan);
    assert_eq!(svc.chunk_directory().len(), 2049);
    let mut end = request(owner, 5);
    end.inventory = Inventory::End;
    call(&mut svc, &mut a, &CHUNK_SYNC, end);
    assert_eq!(svc.chunk_directory().len(), 1);
    assert_eq!(svc.chunk_directory().used_bytes(), 128);
}

#[test]
fn router_restart_requires_inventory_rebuild() {
    let (mut old, mut a, _) = env();
    let id = register(&mut old, &mut a, "a", 42).identity;
    let (mut new, mut a, _) = env();
    assert_eq!(
        call(&mut new, &mut a, &CHUNK_SYNC, request(id, 1)).action,
        SyncAction::ReRegister
    );
    let replacement = register(&mut new, &mut a, "a", 42).identity;
    assert_ne!(replacement.router_epoch, id.router_epoch);
    let mut sync = request(replacement, 1);
    sync.inventory = Inventory::Complete;
    sync.mutations.push(put([9; 16], 1));
    call(&mut new, &mut a, &CHUNK_SYNC, sync);
    let status = call(
        &mut new,
        &mut a,
        &ADMIN_CHUNK_STATUS,
        AdminChunkStatusReq {},
    );
    assert_eq!(status.directory_entries, 1);
    assert_eq!(status.stale_reports_rejected, 1);
}

fn enroll(svc: &mut Service, name: &str) -> keel_router::NodeId {
    svc.router_mut()
        .register_node(
            RegisterNodeReq {
                proc_name: name.into(),
                control_ep: "control".into(),
                link_addr: None,
                transport_peer_addr: format!("loopback:{name}"),
                host_mem_bytes: 1 << 24,
                preprocess: Some(PreprocessWorkerInfo {
                    ep_name: name.into(),
                    models: vec!["m".into()],
                    cpu_cores: 1,
                    stash_capacity_bytes: 1024,
                }),
                host_pools: vec![],
                frontier_pools: Vec::new(),
                replicas: vec![],
                node_id: None,
                incarnation: Default::default(),
                assignment_generation: 0,
            },
            None,
            None,
        )
        .unwrap()
        .node_id
}

fn take_over(id: WorkerIdentity, seq: u64, source: ChunkLocation, epoch: u64) -> ChunkSyncRequest {
    let mut out = request(id, seq);
    out.mutations.push(ChunkMutation::Publish {
        key: [1; 16],
        generation: 17,
        offset: 4096,
        len: 128,
        expected: Some(source),
        source_drain_epoch: epoch,
    });
    out
}

#[test]
fn planned_replacement_waits_for_inventory_and_source_confirmation_and_survives_target_loss() {
    use keel_router::{KvMigrationSpec, NodeLifecycle};
    use std::time::Duration;
    let (mut svc, mut a, mut b) = env();
    let node = enroll(&mut svc, "a");
    let source_id = register(&mut svc, &mut a, "a", 1).identity;
    let dest_id = register(&mut svc, &mut b, "b", 1).identity;
    let drain = |svc: &mut Service| {
        svc.router_mut()
            .submit_command(
                node,
                keel_router::NodeCommand::Drain(keel_router::DrainSpec {
                    migration: Some(KvMigrationSpec::default()),
                    timeout_ms: Some(Duration::ZERO).map(|v| v.as_millis() as u64),
                    ..Default::default()
                }),
            )
            .unwrap();
        assert_eq!(
            svc.router().cluster().node(node).unwrap().lifecycle,
            NodeLifecycle::Draining
        );
    };
    let phase = |svc: &mut Service, ep: &mut Endpoint, seq, epoch| {
        let mut inv = request(source_id, seq);
        inv.inventory = Inventory::Complete;
        inv.drain_epoch = epoch;
        inv.mutations = vec![put([1; 16], 1)];
        let reply = call(svc, ep, &CHUNK_SYNC, inv);
        assert!(reply.migrate.is_empty());
        let mut ready = request(source_id, seq + 1);
        ready.drain_epoch = reply.drain_epoch;
        ready.applied_revision = reply.to_revision;
        ready.drain_ready = true;
        call(svc, ep, &CHUNK_SYNC, ready)
    };
    drain(&mut svc);
    // A delayed pre-drain heartbeat cannot declare an empty inventory.
    let mut late = request(source_id, 1);
    late.drain_ready = true;
    let reply = call(&mut svc, &mut a, &CHUNK_SYNC, late);
    assert_eq!(reply.mode, ChunkMode::Draining);
    assert!(
        svc.router_mut()
            .submit_command(node, keel_router::NodeCommand::Start(None))
            .is_err()
    );
    let first = phase(&mut svc, &mut a, 2, reply.drain_epoch);
    let expected = first.migrate[0].1;
    assert_eq!(expected.worker, source_id);
    assert!(!call(&mut svc, &mut a, &CHUNK_UNREGISTER, source_id));
    svc.router_mut()
        .submit_command(node, keel_router::NodeCommand::Resume)
        .unwrap();
    drain(&mut svc);
    let mut heartbeat = request(source_id, 4);
    heartbeat.drain_ready = true;
    heartbeat.drain_epoch = reply.drain_epoch;
    let next = call(&mut svc, &mut a, &CHUNK_SYNC, heartbeat);
    assert_ne!(first.drain_epoch, next.drain_epoch);
    let second = phase(&mut svc, &mut a, 5, next.drain_epoch);
    // Even when the data hasn't changed, a cancelled transfer is not authoritative.
    call(
        &mut svc,
        &mut b,
        &CHUNK_SYNC,
        take_over(dest_id, 1, expected, first.drain_epoch),
    );
    assert_eq!(svc.chunk_directory().location(&[1; 16]), Some(expected));
    let moved = call(
        &mut svc,
        &mut b,
        &CHUNK_SYNC,
        take_over(dest_id, 2, expected, second.drain_epoch),
    );
    assert_eq!(
        svc.chunk_directory().location(&[1; 16]).unwrap().worker,
        dest_id
    );
    assert_eq!(
        svc.router().cluster().node(node).unwrap().lifecycle,
        NodeLifecycle::Draining
    );
    // Losing the destination before the source has acknowledged the new location must
    // make the original copy available for another attempt.
    assert!(call(&mut svc, &mut b, &CHUNK_UNREGISTER, dest_id));
    let mut ready = request(source_id, 7);
    ready.applied_revision = moved.to_revision;
    ready.drain_epoch = second.drain_epoch;
    ready.drain_ready = true;
    let retried = call(&mut svc, &mut a, &CHUNK_SYNC, ready.clone());
    assert_eq!(retried.migrate, vec![([1; 16], expected)]);
    let dest2 = register(&mut svc, &mut b, "b", 2).identity;
    let moved = call(
        &mut svc,
        &mut b,
        &CHUNK_SYNC,
        take_over(dest2, 1, expected, second.drain_epoch),
    );
    ready.applied_revision = moved.to_revision;
    ready.report_seq += 1;
    call(&mut svc, &mut a, &CHUNK_SYNC, ready);
    assert_eq!(
        svc.router().cluster().node(node).unwrap().lifecycle,
        NodeLifecycle::Stopped
    );
    assert_eq!(
        svc.chunk_directory().location(&[1; 16]).unwrap().worker,
        dest2
    );
    assert_eq!(
        register(&mut svc, &mut a, "a", 1).action,
        SyncAction::Fenced
    );
}

#[test]
fn direct_failure_invalidates_unconfirmed_inventory_while_new_process_can_rejoin() {
    let (mut svc, mut a, _) = env();
    let node = enroll(&mut svc, "a");
    let id = register(&mut svc, &mut a, "a", 1).identity;
    let mut seq = request(id, 1);
    seq.inventory = Inventory::Begin;
    seq.mutations = vec![put([1; 16], 1)];
    call(&mut svc, &mut a, &CHUNK_SYNC, seq.clone());
    svc.router_mut().on_node_down(node);
    assert!(svc.chunk_directory().is_empty());
    assert_eq!(svc.chunk_directory().budget_bytes(), 0);
    let replacement = enroll(&mut svc, "a");
    assert_ne!(node, replacement);
    let next = register(&mut svc, &mut a, "a", 2);
    assert_eq!(next.action, SyncAction::Continue);
    assert_ne!(next.identity, id);
    assert_eq!(
        call(&mut svc, &mut a, &CHUNK_SYNC, seq).action,
        SyncAction::ReRegister
    );
    assert!(svc.chunk_directory().is_empty());
}

#[test]
fn cancelling_before_the_drain_barrier_preserves_a_workers_admission_state() {
    let (mut svc, mut a, _) = env();
    let node = enroll(&mut svc, "a");
    let id = register(&mut svc, &mut a, "a", 11).identity;
    let mut init = request(id, 1);
    init.inventory = Inventory::Complete;
    init.capacity.accepting_spill = true;
    init.capacity.free_bytes = 1024;
    init.mutations = vec![put([3; 16], 1)];
    call(&mut svc, &mut a, &CHUNK_SYNC, init);
    svc.router_mut()
        .submit_command(
            node,
            keel_router::NodeCommand::Drain(keel_router::DrainSpec {
                migration: Some(Default::default()),
                timeout_ms: Some(std::time::Duration::ZERO).map(|v| v.as_millis() as u64),
                ..Default::default()
            }),
        )
        .unwrap();
    svc.router_mut()
        .submit_command(node, keel_router::NodeCommand::Resume)
        .unwrap();
    let status = call(
        &mut svc,
        &mut a,
        &ADMIN_CHUNK_STATUS,
        AdminChunkStatusReq {},
    );
    assert_eq!(status.workers[0].mode, ChunkMode::Active);
    assert!(status.workers[0].capacity.accepting_spill);
    assert_eq!(status.workers[0].capacity.free_bytes, 1024);
    assert_eq!(status.workers[0].entries, 1);
    let snap = call(
        &mut svc,
        &mut a,
        &CHUNK_SNAPSHOT,
        ChunkSnapshotReq {
            identity: id,
            ..Default::default()
        },
    );
    assert!(snap.peers[0].capacity.accepting_spill);
}

#[test]
fn full_inventory_replacement_cannot_lose_new_locations_to_obsolete_accounting() {
    let (mut svc, mut a, _) = env();
    let id = register(&mut svc, &mut a, "a", 11).identity;
    for seq in 1..=2 {
        let mut scan = request(id, seq);
        scan.inventory = Inventory::Complete;
        scan.mutations = (0..4)
            .map(|i| ChunkMutation::Publish {
                key: [(seq * 10 + i) as u8; 16],
                offset: i << 22,
                generation: seq * 10 + i,
                len: 1 << 22,
                expected: None,
                source_drain_epoch: 0,
            })
            .collect();
        call(&mut svc, &mut a, &CHUNK_SYNC, scan);
        assert_eq!(svc.chunk_directory().len(), 4);
        assert_eq!(svc.chunk_directory().used_bytes(), 1 << 24);
    }
    assert!(svc.chunk_directory().location(&[10; 16]).is_none());
    assert!(svc.chunk_directory().location(&[20; 16]).is_some());
}

#[test]
fn reordered_reports_match_a_single_owner_reference_across_worker_replacements() {
    use std::collections::BTreeMap;
    let (mut svc, a, b) = env();
    let mut workers = [a, b];
    let mut ids = [
        register(&mut svc, &mut workers[0], "a", 1).identity,
        register(&mut svc, &mut workers[1], "b", 1).identity,
    ];
    let mut seq = [0u64; 2];
    let mut mirror = BTreeMap::<ChunkKey, ChunkLocation>::new();
    let mut applied = 0;
    let mut model = BTreeMap::<ChunkKey, ChunkLocation>::new();
    let mut random = 0x128abcea13u64;
    for step in 1..=1500u64 {
        random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
        let index = (random >> 61) as usize % 2;
        let ep = &mut workers[index];
        let id = ids[index];
        let key = [(random >> 32) as u8 % 32; 16];
        let generation = step;
        let mut q = request(id, seq[index] + 1);
        q.applied_revision = applied;
        match (random >> 16) % 17 {
            0 => {
                let replacement = register(&mut svc, ep, ["a", "b"][index], step + 1);
                ids[index] = replacement.identity;
                seq[index] = 0;
                model.retain(|_, l| l.worker != id);
                assert_eq!(
                    call(&mut svc, ep, &CHUNK_SYNC, q).action,
                    SyncAction::ReRegister
                );
                continue;
            }
            1 => {
                q.report_seq += 1;
                assert_eq!(
                    call(&mut svc, ep, &CHUNK_SYNC, q).action,
                    SyncAction::ReRegister
                );
                continue;
            }
            2..=5 => {
                if let Some(previous) = model.get(&key).copied() {
                    let retired = if random & 1 == 0 {
                        previous.generation
                    } else {
                        previous.generation - 1
                    };
                    q.mutations.push(ChunkMutation::Evict {
                        key,
                        generation: retired,
                    });
                    if previous.worker == id && previous.generation == retired {
                        model.remove(&key);
                    }
                }
            }
            6..=7 => {
                if let Some(mut loc) = model.get(&key).copied() {
                    if random & 1 == 0 {
                        model.remove(&key);
                    } else {
                        loc.generation -= 1;
                    }
                    q.stale.push((key, loc));
                }
            }
            _ => {
                q.mutations.push(put(key, generation));
                if model.get(&key).is_none_or(|l| l.worker == id) {
                    model.insert(
                        key,
                        ChunkLocation {
                            worker: id,
                            generation,
                            offset: generation * 256,
                            len: 128,
                        },
                    );
                }
            }
        }
        let reply = call(&mut svc, ep, &CHUNK_SYNC, q.clone());
        assert_eq!(reply.action, SyncAction::Continue);
        assert_eq!(reply.ack_report_seq, q.report_seq);
        if random & 4 != 0 {
            assert_eq!(call(&mut svc, ep, &CHUNK_SYNC, q), reply);
        }
        seq[index] += 1;
        if random & 8 != 0 || step == 1500 {
            for c in reply.changes {
                match c {
                    ChunkChange::Upsert(k, l) => {
                        mirror.insert(k, l);
                    }
                    ChunkChange::Remove(k, l) => {
                        if mirror.get(&k) == Some(&l) {
                            mirror.remove(&k);
                        }
                    }
                    ChunkChange::RemovePeer(dead) => mirror.retain(|_, l| l.worker != dead),
                    ChunkChange::Peer(_) => {}
                }
            }
            applied = reply.to_revision;
            assert_eq!(model, mirror);
        }
        assert_eq!(svc.chunk_directory().len(), model.len());
        assert_eq!(svc.chunk_directory().used_bytes(), model.len() as u64 * 128);
        for (k, v) in &model {
            assert_eq!(svc.chunk_directory().location(k), Some(*v));
        }
    }
}

#[test]
fn assigned_arena_waits_for_a_late_controller_before_temporary_stop_and_reassignment() {
    use keel_router::{AssignedPreprocessSpec, NodeAssignment, NodeLifecycle};
    let (mut svc, mut a, _) = env();
    let node = enroll(&mut svc, "a");
    let assignment = NodeAssignment {
        generation: 1,
        preprocess: Some(AssignedPreprocessSpec {
            ep_name: "a".into(),
            chunk_cache_bytes: 1 << 24,
            stash_bytes: 1024,
            extra_config_json: String::new(),
        }),
        ..Default::default()
    };
    svc.router_mut()
        .cluster_mut()
        .node_mut(node)
        .unwrap()
        .assignment = Some(assignment.clone());
    assert!(
        svc.router_mut()
            .submit_command(node, keel_router::NodeCommand::Start(None))
            .is_err()
    );
    svc.router_mut()
        .submit_command(
            node,
            keel_router::NodeCommand::Drain(keel_router::DrainSpec {
                migration: Some(Default::default()),
                timeout_ms: None,
                ..Default::default()
            }),
        )
        .unwrap();
    assert_eq!(
        svc.router().cluster().node(node).unwrap().lifecycle,
        NodeLifecycle::Draining
    );
    let registered = register(&mut svc, &mut a, "a", 5);
    assert_eq!(registered.mode, ChunkMode::Draining);
    let mut page = request(registered.identity, 1);
    page.inventory = Inventory::Complete;
    page.drain_epoch = registered.drain_epoch;
    call(&mut svc, &mut a, &CHUNK_SYNC, page);
    let mut ready = request(registered.identity, 2);
    ready.drain_epoch = registered.drain_epoch;
    ready.drain_ready = true;
    call(&mut svc, &mut a, &CHUNK_SYNC, ready);
    assert_eq!(
        svc.router().cluster().node(node).unwrap().lifecycle,
        NodeLifecycle::Stopped
    );
    svc.router_mut()
        .submit_command(node, keel_router::NodeCommand::Start(Some(assignment)))
        .unwrap();
    assert_eq!(
        register(&mut svc, &mut a, "a", 5).action,
        SyncAction::Fenced
    );
    let replacement = register(&mut svc, &mut a, "a", 6);
    assert_eq!(replacement.mode, ChunkMode::Active);
    assert_ne!(replacement.identity, registered.identity);
}

#[test]
fn non_forced_timeout_disarms_the_timer_and_still_waits_for_confirmation() {
    use keel_router::{NodeLifecycle, RouterBudget};
    use std::time::Duration;

    let (mut svc, mut a, _) = env_with_config(RouterConfig {
        reclaim_interval: Duration::ZERO,
        heartbeat_timeout: None,
        ..Default::default()
    });
    let node = enroll(&mut svc, "a");
    let worker = register(&mut svc, &mut a, "a", 1);
    assert!(
        svc.poll_budgeted(RouterBudget::default())
            .deadline
            .is_some()
    );
    svc.router_mut()
        .submit_command(
            node,
            keel_router::NodeCommand::Drain(keel_router::DrainSpec {
                migration: Some(Default::default()),
                timeout_ms: Some(Duration::ZERO).map(|v| v.as_millis() as u64),
                ..Default::default()
            }),
        )
        .unwrap();
    let status = call(
        &mut svc,
        &mut a,
        &ADMIN_CHUNK_STATUS,
        AdminChunkStatusReq {},
    );
    assert!(status.workers[0].drain_timed_out);
    assert_eq!(status.workers[0].mode, ChunkMode::Draining);
    let idle = svc.poll_budgeted(RouterBudget::default());
    assert!(!idle.more);
    assert!(idle.deadline.is_none());
    assert_eq!(
        svc.router().cluster().node(node).unwrap().lifecycle,
        NodeLifecycle::Draining
    );

    let mut sync = request(worker.identity, 1);
    sync.inventory = Inventory::Complete;
    sync.drain_epoch = status.workers[0].drain_epoch;
    let response = call(&mut svc, &mut a, &CHUNK_SYNC, sync);
    let mut ready = request(worker.identity, 2);
    ready.drain_epoch = response.drain_epoch;
    ready.applied_revision = response.to_revision;
    ready.drain_ready = true;
    call(&mut svc, &mut a, &CHUNK_SYNC, ready);
    assert_eq!(
        svc.router().cluster().node(node).unwrap().lifecycle,
        NodeLifecycle::Stopped
    );
}
