//! Host loopback runs the export, import and data movement paths without GPUs.
use keel_engine::{
    CatalogError, KindId, Layouts, LogicalAnchor, LogicalCopy, RankPlace, RegionCatalog, RegionId,
    SlotRef, TransferExecutor,
};
use keel_pages::Geometry;
use keel_transport::{Fabric, FabricConfig, HostOpts, Notifier, Priority, Region, Status};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

fn fabric(label: &str) -> (RegionCatalog, String) {
    let name = format!("catalog-{}-{label}", std::process::id());
    let fabric = Fabric::new(FabricConfig {
        name: name.clone(),
        ..Default::default()
    })
    .unwrap();
    (
        RegionCatalog::new(fabric, Arc::new(Layouts::default())),
        format!("loopback:{name}"),
    )
}

fn shard(catalog: &RegionCatalog, rank: u32, byte: u8) -> (RankPlace, Region) {
    let region = catalog
        .fabric()
        .alloc_host(128, HostOpts::default())
        .unwrap();
    // SAFETY: unique allocation, not yet exported or visible to a mover.
    unsafe { region.host_ptr().unwrap().write_bytes(byte, 128) }
    (
        RankPlace::local(rank, region.clone(), Geometry::single(0, 64, 64)),
        region,
    )
}

#[test]
fn grouped_region_preserves_member_ownership_and_copies_from_two_fabrics() {
    let (worker, w) = fabric("worker");
    let (leader, l) = fabric("leader");
    let (reader, _) = fabric("reader");
    let worker_id = RegionId(1);
    let group = RegionId(7);
    let destination = RegionId(8);
    worker
        .layouts()
        .insert(worker_id, vec![shard(&worker, 3, 0xa3).0]);
    let worker_descriptor = worker.export_versioned(20, worker_id, 9, 6).unwrap();
    leader
        .bind_member_region(
            RegionId(2),
            vec![shard(&leader, 1, 0xa1).0],
            &[(20, w.clone())],
            &worker_descriptor,
        )
        .unwrap();
    // Local assembly precedes global registration. The global ID may change.
    let places = leader.layouts().ranks(RegionId(2)).unwrap();
    leader.layouts().remove(RegionId(2));
    leader.layouts().insert(group, places);
    let exports = leader.export_versioned(10, group, 2, 4).unwrap();
    assert_eq!(exports[0].node_id, 10);
    assert_eq!(exports[1].node_id, 20);
    assert_eq!(exports[1].region, group);
    assert_eq!(exports[1].incarnation, 9);
    assert_eq!(exports[1].generation, 6);
    assert_eq!(
        exports[1].transport_desc,
        worker_descriptor[0].transport_desc
    );
    let peers = [(10, l), (20, w)];
    reader.ensure_imported(&peers, &exports).unwrap();
    reader.ensure_imported(&[], &exports).unwrap();
    assert!(reader.ensure_imported(&[], &exports[..1]).is_err());
    let mut changed = exports.clone();
    changed[1].node_id = 10;
    assert!(reader.ensure_imported(&[], &changed).is_err());
    assert!(reader.export_versioned(30, group, 1, 1).is_err());
    let (one, a) = shard(&reader, 1, 0);
    let (three, b) = shard(&reader, 3, 0);
    reader.layouts().insert(destination, vec![one, three]);
    let slot = |region| SlotRef {
        region,
        index: 1,
        span: None,
    };
    let copy = LogicalCopy {
        kind: KindId(0),
        anchor: LogicalAnchor::Page { index: 0 },
        src: slot(group),
        dst: slot(destination),
    };
    let plan = reader.layouts().plan(&[copy]).unwrap();
    let notify = Notifier::new().unwrap();
    let ticket = TransferExecutor::submit(reader.fabric(), plan, Priority::Expedited, &notify);
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(status) = ticket.try_get() {
            assert_eq!(status, Status::Ok);
            break;
        }
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    for (region, byte) in [(a, 0xa1), (b, 0xa3)] {
        // SAFETY: mover has confirmed completion and the region is retained.
        let bytes = unsafe { std::slice::from_raw_parts(region.host_ptr().unwrap(), 128) };
        assert_eq!(bytes[..64], [0; 64]);
        assert_eq!(bytes[64..], [byte; 64]);
    }
    let snapshot = reader.layouts().snapshot([group, destination]).unwrap();
    reader.remove_peer(20);
    assert!(!snapshot.is_active());
    assert!(reader.layouts().topology(group).is_none());
    assert!(reader.layouts().topology(destination).is_some());
    assert!(matches!(
        reader.ensure_imported(&peers, &exports),
        Err(CatalogError::Invalidated)
    ));
    assert!(matches!(
        reader.ensure_imported(&peers, &exports[..1]),
        Err(CatalogError::Invalidated)
    ));
    let mut fresh = exports.clone();
    fresh[1].incarnation += 1;
    reader.ensure_imported(&peers, &fresh).unwrap();
    reader.remove_peer(10);
    assert!(!reader.is_imported(group));
    leader.remove_peer(20);
    assert!(leader.layouts().topology(group).is_none());
}

#[test]
fn grouped_import_is_atomic_under_replacement_and_concurrent_retirement() {
    let (a, addr_a) = fabric("left");
    let (b, addr_b) = fabric("right");
    let (reader, _) = fabric("consumer");
    let id = RegionId(12);
    a.layouts().insert(id, vec![shard(&a, 0, 0x40).0]);
    b.layouts().insert(id, vec![shard(&b, 1, 0x41).0]);
    let mut exports = a.export_versioned(1, id, 1, 3).unwrap();
    exports.extend(b.export_versioned(2, id, 2, 8).unwrap());
    let peers = [(1, addr_a), (2, addr_b)];
    let mut broken = exports.clone();
    broken[1].transport_desc.clear();
    let mut other = exports[0].clone();
    other.region = RegionId(11);
    broken.push(other);
    assert!(reader.ensure_imported(&peers, &broken).is_err());
    for r in [RegionId(11), id] {
        assert!(!reader.is_imported(r));
    }
    let mut bad = exports.clone();
    bad[1].rank = 0;
    assert!(reader.ensure_imported(&peers, &bad).is_err());
    let start = Barrier::new(4);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                start.wait();
                reader.ensure_imported(&peers, &exports).unwrap();
            });
        }
    });
    let initial = reader.layouts().snapshot([id]).unwrap();
    let barrier = Barrier::new(3);
    std::thread::scope(|scope| {
        for i in 0..3 {
            let (reader, barrier, peers, exports) = (&reader, &barrier, &peers, &exports);
            scope.spawn(move || {
                let op = i;
                barrier.wait();
                match op {
                    0 => reader.remove_peer(2),
                    1 => reader.remove_regions(&[id]),
                    _ => {
                        for _ in 0..64 {
                            match reader.ensure_imported(peers, exports) {
                                Ok(()) | Err(CatalogError::Invalidated) => {}
                                Err(err) => panic!("unexpected import result {err}"),
                            }
                        }
                    }
                }
            });
        }
    });
    assert!(!initial.is_active());
    assert!(!reader.is_imported(id));
    assert!(matches!(
        reader.ensure_imported(&peers, &exports),
        Err(CatalogError::Invalidated)
    ));
    let local = shard(&reader, 0, 0x42).0;
    reader.layouts().insert(id, vec![local]);
    reader.remove_peer(1);
    reader.remove_regions(&[id]);
    assert!(reader.layouts().snapshot([id]).unwrap().is_active());
}

#[test]
fn workload_restart_replaces_the_transport_without_reopening_stale_mappings() {
    let (old, a) = fabric("workload-old");
    let (new, b) = fabric("workload-new");
    let (reader, _) = fabric("workload-reader");
    let id = RegionId(12);
    old.layouts().insert(id, vec![shard(&old, 0, 1).0]);
    new.layouts().insert(id, vec![shard(&new, 0, 2).0]);
    let stale = old.export_versioned(1, id, 11, 1).unwrap();
    let fresh = new.export_versioned(1, id, 11, 2).unwrap();
    let (late, _) = fabric("workload-late");
    late.retire_workload(1, 11, 1);
    assert!(matches!(
        late.ensure_imported(&[(1, a.clone())], &stale),
        Err(CatalogError::Invalidated)
    ));
    reader.ensure_imported(&[(1, a.clone())], &stale).unwrap();
    reader.remove_peer(1);
    assert!(reader.ensure_imported(&[(1, a)], &stale).is_err());
    reader.ensure_imported(&[(1, b)], &fresh).unwrap();
    reader.retire_workload(1, 11, 1);
    reader.ensure_imported(&[], &fresh).unwrap();
    assert!(reader.layouts().snapshot([id]).unwrap().is_active());
}

#[test]
fn copy_between_separate_peers_uses_a_bounded_relay() {
    let (src, a) = fabric("read-side");
    let (dst, b) = fabric("write-side");
    let (coordinator, _) = fabric("relay");
    let source = RegionId(1);
    let target = RegionId(2);
    let (output, bytes) = shard(&dst, 0, 0);
    src.layouts().insert(source, vec![shard(&src, 0, 91).0]);
    dst.layouts().insert(target, vec![output]);
    let mut descriptors = src.export_versioned(1, source, 1, 1).unwrap();
    descriptors.extend(dst.export_versioned(2, target, 1, 1).unwrap());
    coordinator
        .ensure_imported(&[(1, a), (2, b)], &descriptors)
        .unwrap();
    let slot = |region| SlotRef {
        region,
        index: 0,
        span: None,
    };
    let plan = coordinator
        .layouts()
        .plan(&[LogicalCopy {
            kind: KindId(0),
            anchor: LogicalAnchor::Page { index: 0 },
            src: slot(source),
            dst: slot(target),
        }])
        .unwrap();
    let notify = Notifier::new().unwrap();
    let ticket = TransferExecutor::submit(coordinator.fabric(), plan, Priority::Expedited, &notify);
    let limit = Instant::now() + Duration::from_secs(4);
    loop {
        if let Some(status) = ticket.try_get() {
            assert_eq!(status, Status::Ok);
            break;
        }
        assert!(Instant::now() < limit);
        std::thread::yield_now();
    }
    // SAFETY: the completed transfer was the only writer.
    let data = unsafe { std::slice::from_raw_parts(bytes.host_ptr().unwrap(), 128) };
    assert_eq!(data[..64], [91; 64]);
    assert_eq!(data[64..], [0; 64]);
}

#[test]
fn mapping_refresh_preserves_sibling_and_rejects_stale_descriptor() {
    let (owner, address) = fabric("extent-owner");
    let (reader, _) = fabric("extent-reader");
    let (a, b) = (RegionId(40), RegionId(41));
    for rid in [a, b] {
        owner.layouts().insert(rid, vec![shard(&owner, 0, 1).0]);
    }
    let original = owner.export_versioned(2, a, 7, 3).unwrap();
    let sibling = owner.export_versioned(2, b, 7, 3).unwrap();
    reader
        .ensure_imported(
            &[(2, address)],
            &[original.clone(), sibling.clone()].concat(),
        )
        .unwrap();
    let old = reader.layouts().topology(a).unwrap();
    let other = reader.layouts().topology(b).unwrap();
    owner.layouts().insert(a, vec![shard(&owner, 0, 2).0]);
    let mut new = owner.export_versioned(2, a, 7, 3).unwrap();
    new[0].mapping_generation = 1;
    reader.ensure_imported(&[], &new).unwrap();
    assert!(!old.is_active());
    assert!(Arc::ptr_eq(&other, &reader.layouts().topology(b).unwrap()));
    reader.ensure_imported(&[], &sibling).unwrap();
    assert!(reader.ensure_imported(&[], &original).is_err());
    reader.remove_regions(&[a]);
    assert!(reader.ensure_imported(&[], &new).is_err());
    new[0].mapping_generation = 2;
    reader.ensure_imported(&[], &new).unwrap();
}

#[test]
fn publication_requires_a_live_workload() {
    let (owner, addr) = fabric("staging-owner");
    let (reader, _) = fabric("staging-reader");
    let reader = Arc::new(reader);
    let id = RegionId(333);
    owner.layouts().insert(id, vec![shard(&owner, 0, 1).0]);
    let spec = owner.export_versioned(7, id, 1, 1).unwrap();
    let publish = reader.prepare_import(&[(7, addr)], &spec).unwrap();
    assert!(!reader.is_imported(id));
    reader.retire_workload(7, 1, 1);
    assert!(matches!(publish(), Err(CatalogError::Invalidated)));
    assert!(!reader.is_imported(id));
}

#[test]
fn socket_replacement_keeps_workload_identity_but_invalidates_old_snapshots() {
    use keel_transport::{Batch, ControlConfig, Loc, Op, RegionRef, SubmitOpts, Transfer};

    let owner = RegionCatalog::new(
        Fabric::new(FabricConfig {
            cuda: None,
            control: Some(ControlConfig {
                listen: Some("127.0.0.1:0".parse().unwrap()),
                ..Default::default()
            }),
            ..Default::default()
        })
        .unwrap(),
        Arc::new(Layouts::default()),
    );
    let peers = [(
        7,
        owner.fabric().capabilities().control.unwrap().to_string(),
    )];
    let reader = Arc::new(fabric("socket-replacement").0);
    let (a, b) = (RegionId(80), RegionId(81));
    let (rank, mem) = shard(&owner, 0, 0);
    owner.layouts().insert(a, vec![rank]);
    owner.layouts().insert(b, vec![shard(&owner, 0, 0).0]);
    let known = owner.export_versioned(7, a, 2, 3).unwrap();
    let fresh = owner.export_versioned(7, b, 2, 3).unwrap();
    reader.ensure_imported(&peers, &known).unwrap();
    let old = reader.layouts().snapshot([a]).unwrap();
    let stale = reader.prepare_import(&[], &fresh).unwrap();
    let cached = reader.prepare_import(&[], &known).unwrap();
    reader.fabric().disconnect_peers();
    assert!(!old.is_active());
    assert!(!reader.is_imported(a));
    assert!(matches!(cached(), Err(CatalogError::Invalidated)));
    assert!(matches!(stale(), Err(CatalogError::Invalidated)));
    assert!(!reader.is_imported(b));

    // An unknown region must bypass a disconnected cached peer even if
    // the announcement omits its unchanged address. Rebind the older region
    // through this new session and reject a racing late commit.
    reader.ensure_imported(&[], &fresh).unwrap();
    let delayed = reader.prepare_import(&[], &known).unwrap();
    reader.ensure_imported(&peers, &known).unwrap();
    assert!(matches!(delayed(), Err(CatalogError::Invalidated)));
    assert!(!old.is_active());
    let live = reader.layouts().snapshot([a, b]).unwrap();
    let fill = |region: &RegionRef| {
        let RegionRef::Remote(r) = region else {
            panic!("expected remote")
        };
        let op = Op::remote_copy(
            r.peer().clone(),
            vec![Transfer::fill(0x6b, Loc::span(r, 0, 128))],
        );
        reader
            .fabric()
            .submit(Batch::new(vec![op]), SubmitOpts::default())
            .wait()
            .is_ok()
    };
    assert!(!fill(&old.get(a).unwrap().ranks[0].region));
    assert!(fill(&live.get(a).unwrap().ranks[0].region));
    // SAFETY: the only writer has acknowledged completion.
    assert_eq!(
        unsafe { std::slice::from_raw_parts(mem.host_ptr().unwrap(), 128) },
        &[0x6b; 128]
    );

    reader.fabric().disconnect_peers();
    let repair = reader.prepare_import(&peers, &known).unwrap();
    reader.retire_workload(7, 2, 3);
    assert!(matches!(repair(), Err(CatalogError::Invalidated)));
    assert!(matches!(
        reader.ensure_imported(&peers, &known),
        Err(CatalogError::Invalidated)
    ));
}

#[test]
fn revoke_during_prepare_fences_the_whole_publication() {
    let (owner, addr) = fabric("revoke-source");
    let reader = Arc::new(fabric("revoke-reader").0);
    let (a, b) = (RegionId(85), RegionId(86));
    for id in [a, b] {
        owner.layouts().insert(id, vec![shard(&owner, 0, 1).0]);
    }
    let known = owner.export_versioned(3, a, 4, 7).unwrap();
    let fresh = owner.export_versioned(3, b, 4, 7).unwrap();
    reader.ensure_imported(&[(3, addr)], &known).unwrap();
    let pending = reader
        .prepare_import(&[], &[known.clone(), fresh].concat())
        .unwrap();
    owner.layouts().insert(a, vec![shard(&owner, 0, 2).0]);
    assert!(matches!(pending(), Err(CatalogError::Invalidated)));
    assert!(!reader.is_imported(b));
    assert!(!reader.is_imported(a));
    assert!(reader.ensure_imported(&[], &known).is_err());
    let mut changed = owner.export_versioned(3, a, 4, 7).unwrap();
    assert!(
        matches!(reader.ensure_imported(&[], &changed),Err(CatalogError::InvalidRegion(id)) if id==a)
    );
    changed[0].mapping_generation += 1;
    reader.ensure_imported(&[], &changed).unwrap();
    assert!(reader.is_imported(a));
}

#[test]
fn publication_only_depends_on_its_regions_and_workload_epochs() {
    let (owner, addr) = fabric("overlap-source");
    let reader = Arc::new(fabric("overlap-reader").0);
    let (a, b) = (RegionId(110), RegionId(111));
    let peers = [(7, addr)];
    for id in [a, b] {
        owner.layouts().insert(id, vec![shard(&owner, 0, 1).0]);
    }
    let first = owner.export_versioned(7, a, 4, 2).unwrap();
    let second = owner.export_versioned(7, b, 4, 2).unwrap();
    let publish_a = reader.prepare_import(&peers, &first).unwrap();
    let publish_b = reader.prepare_import(&peers, &second).unwrap();
    reader.remove_regions(&[b]);
    reader.remove_peer(8);
    reader.retire_workload(7, 4, 1);
    reader.retire_workload(9, 5, 3);
    assert!(matches!(publish_b(), Err(CatalogError::Invalidated)));
    publish_a().unwrap();
    assert!(reader.is_imported(a));
    assert!(!reader.is_imported(b));

    let publish_b = reader.prepare_import(&[], &second).unwrap();
    reader.remove_regions(&[a]);
    publish_b().unwrap();
    assert!(reader.is_imported(b));
}

#[test]
fn loss_of_one_member_invalidates_the_entire_inflight_import() {
    let (owner_a, addr_a) = fabric("member-a");
    let (owner_b, addr_b) = fabric("member-b");
    let reader = Arc::new(fabric("member-reader").0);
    let (group, sibling) = (RegionId(113), RegionId(114));
    let peers = [(7, addr_a), (8, addr_b)];
    owner_a
        .layouts()
        .insert(group, vec![shard(&owner_a, 0, 1).0]);
    owner_b
        .layouts()
        .insert(group, vec![shard(&owner_b, 1, 2).0]);
    owner_a
        .layouts()
        .insert(sibling, vec![shard(&owner_a, 0, 3).0]);
    let mut all = owner_a.export_versioned(7, group, 1, 2).unwrap();
    all.extend(owner_b.export_versioned(8, group, 1, 2).unwrap());
    all.extend(owner_a.export_versioned(7, sibling, 1, 2).unwrap());
    let publish = reader.prepare_import(&peers, &all).unwrap();
    reader.remove_peer(8);
    assert!(matches!(publish(), Err(CatalogError::Invalidated)));
    assert!(!reader.is_imported(group));
    assert!(!reader.is_imported(sibling));
}

#[test]
fn retiring_an_intervening_owner_fences_a_late_first_import_of_the_same_id() {
    let (a, addr_a) = fabric("race-owner-a");
    let (b, addr_b) = fabric("race-owner-b");
    let reader = Arc::new(fabric("race-owner-reader").0);
    let id = RegionId(115);
    a.layouts().insert(id, vec![shard(&a, 0, 1).0]);
    b.layouts().insert(id, vec![shard(&b, 0, 2).0]);
    let first = a.export_versioned(7, id, 1, 1).unwrap();
    let second = b.export_versioned(8, id, 1, 1).unwrap();
    let delayed = reader.prepare_import(&[(7, addr_a)], &first).unwrap();
    reader.ensure_imported(&[(8, addr_b)], &second).unwrap();
    reader.remove_peer(8);
    assert!(matches!(delayed(), Err(CatalogError::Invalidated)));
    assert!(!reader.is_imported(id));
}

#[test]
fn two_slow_resolves_share_one_deadline_and_publish_neither_region() {
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    fn frame(stream: &mut TcpStream) -> Vec<u8> {
        let mut buf = vec![0; 16];
        stream.read_exact(&mut buf).unwrap();
        let n = u32::from_le_bytes(buf[..4].try_into().unwrap()) as usize;
        buf.resize(16 + n, 0);
        stream.read_exact(&mut buf[16..]).unwrap();
        buf
    }
    let owner = RegionCatalog::new(
        Fabric::new(FabricConfig {
            control: Some(keel_transport::ControlConfig {
                listen: Some("127.0.0.1:0".parse().unwrap()),
                ..Default::default()
            }),
            cuda: None,
            ..Default::default()
        })
        .unwrap(),
        Arc::new(Layouts::default()),
    );
    let addr = owner.fabric().capabilities().control.unwrap();
    let (reader, _) = fabric("shared-deadline");
    let reader = Arc::new(reader);
    let mut specs = Vec::new();
    for id in [RegionId(1), RegionId(2)] {
        owner.layouts().insert(id, vec![shard(&owner, 0, 7).0]);
        specs.extend(owner.export_versioned(1, id, 1, 1).unwrap());
    }
    let proxy = TcpListener::bind("127.0.0.1:0").unwrap();
    let peers = [(1, proxy.local_addr().unwrap().to_string())];
    let relay = std::thread::spawn(move || {
        let (mut client, _) = proxy.accept().unwrap();
        let mut server = TcpStream::connect(addr).unwrap();
        for socket in [&client, &server] {
            socket
                .set_read_timeout(Some(Duration::from_secs(3)))
                .unwrap();
        }
        // The hello is immediate. Each reply fits the budget in isolation.
        for i in 0..3 {
            server.write_all(&frame(&mut client)).unwrap();
            let reply = frame(&mut server);
            if i != 0 {
                std::thread::sleep(Duration::from_millis(200));
            }
            client.write_all(&reply).unwrap();
        }
    });
    let result = reader.prepare_import_until(
        &peers,
        &specs,
        Instant::now() + Duration::from_millis(320),
        &|| false,
    );
    assert!(matches!(
        result,
        Err(CatalogError::Transport(
            keel_transport::Error::PeerUnreachable(_)
        ))
    ));
    relay.join().unwrap();
    assert!(!reader.is_imported(RegionId(1)) && !reader.is_imported(RegionId(2)));
}
