//! Physical restart uses verified persistent slot inventories.
use keel_pages::{
    Admit, Coverage, Directory, KindId, KindSet, PageKey, PoolClass, PoolId, PoolSpec, Reclaim,
    RegionId, RestoreError, Restored, SlotId, SnapshotError,
};

fn pool(d: &mut Directory, class: PoolClass, regions: &[RegionId]) -> PoolId {
    let quotas: Vec<_> = regions.iter().map(|&region| (region, 16)).collect();
    d.add_pool(&PoolSpec {
        class,
        quotas: &quotas,
        next: None,
    })
    .unwrap()
}

fn inventory() -> (Directory, PoolId, PoolId, PoolId) {
    let mut d = Directory::new(&[Coverage::EveryPage, Coverage::EveryPage, Coverage::Boundary]);
    let regions = [0, 1, 2].map(|kind| d.add_region(KindId(kind), 32).unwrap());
    let first = pool(&mut d, PoolClass::Persistent, &regions);
    let second = pool(&mut d, PoolClass::Persistent, &regions);
    let workspace = [0, 1].map(|kind| d.add_region(KindId(kind), 16).unwrap());
    let w = pool(&mut d, PoolClass::Workspace, &workspace);
    (d, first, second, w)
}

fn component(key: u32, prev: Option<u32>, kind: u16, pool: PoolId, stamp: u64) -> Restored {
    Restored {
        span: None,
        slot: SlotId::new(RegionId(kind.into()), key),
        key: PageKey(key.into()),
        prev: prev.map(|k| PageKey(k.into())),
        kind: KindId(kind),
        pool: Some(pool),
        stamp: Some(stamp),
    }
}

#[test]
fn restart_preserves_owners_boundary_and_independent_pool_victims() {
    let (mut d, a, b, _) = inventory();
    let mut entries = Vec::new();
    for (key, prev, age_a, age_b) in [
        (1, None, 9, 8),
        (2, Some(1), 7, 1),
        (3, Some(1), 2, 4),
        (4, None, 1, 7),
    ] {
        entries.push(component(key, prev, 0, a, age_a));
        entries.push(component(key, prev, 1, b, age_b));
    }
    entries.push(component(2, Some(1), 2, a, 7));
    d.restore(&entries).unwrap();
    let snapshot: Vec<_> = d.snapshot(|_| true).unwrap().collect();
    assert_eq!(snapshot.len(), entries.len());
    let (mut resumed, _, _, _) = inventory();
    let report = resumed.restore(&snapshot).unwrap();
    assert_eq!((report.pages, report.copies, report.rejected), (4, 9, 0));
    for entry in &entries {
        assert_eq!(resumed.owner(entry.key, entry.kind), Some(entry.slot));
    }
    let keys = [PageKey(1), PageKey(2)];
    let need = [KindId(2)].into_iter().collect();
    assert_eq!(resumed.query(&keys, need).usable, 2);
    for (p, kind, victim) in [(a, KindId(0), 4), (b, KindId(1), 2)] {
        let req = Reclaim {
            pool: p,
            kind,
            target_free: resumed.available(p, kind) + 1,
            max_nodes: 1,
        };
        for dir in [&mut d, &mut resumed] {
            assert_eq!(dir.reclaim(&req, &mut Vec::new()).pages_removed, 1);
            assert!(dir.replicas(PageKey(victim)).is_none());
            dir.check_invariants().unwrap();
        }
    }
}

#[test]
fn filtering_drops_incomplete_ancestors_and_prunes_only_their_descendants() {
    let (mut d, a, b, w) = inventory();
    let mut entries = Vec::new();
    for (key, prev, pool) in [
        (1, None, a),
        (2, Some(1), b),
        (3, Some(2), a),
        (4, Some(1), a),
        (5, None, b),
        (6, Some(5), a),
    ] {
        entries.push(component(key, prev, 0, a, 1));
        entries.push(component(key, prev, 1, pool, 2));
        entries.push(component(key, prev, 2, b, 3));
    }
    d.restore(&entries).unwrap();
    let mut selected = Vec::new();
    let snapshot: Vec<_> = d
        .snapshot(|id| {
            selected.push(id);
            id == a
        })
        .unwrap()
        .collect();
    assert_eq!(selected, [a, b]);
    assert!(!selected.contains(&w));
    assert_eq!(snapshot.len(), 4);
    assert!(
        snapshot
            .iter()
            .all(|e| e.pool == Some(a) && e.kind != KindId(2))
    );
    let (mut resumed, _, _, _) = inventory();
    let report = resumed.restore(&snapshot).unwrap();
    assert_eq!(
        (report.pages, report.orphaned_pages, report.rejected),
        (2, 0, 0)
    );
    let hit = resumed.query(&[PageKey(1), PageKey(4)], [KindId(2)].into_iter().collect());
    assert_eq!((hit.deepest, hit.usable), (2, 0));
    assert_eq!(d.page_count(), 6);
    assert_eq!(d.snapshot(|_| false).unwrap().count(), 0);
    resumed.check_invariants().unwrap();
}

#[test]
fn leases_pins_and_outstanding_transfers_fence_export_and_import() {
    let (mut d, a, _, w) = inventory();
    d.restore(&[component(1, None, 0, a, 1), component(1, None, 1, a, 1)])
        .unwrap();
    let keys = [PageKey(1)];
    let pin = d.pin_prefix(&keys, 1).unwrap();
    assert!(matches!(d.snapshot(|_| true), Err(SnapshotError::Busy)));
    d.unpin_prefix(pin).unwrap();

    let lease = d
        .admit(&Admit {
            keys: &keys,
            use_pages: 1,
            need: KindSet::new(),
            workspace: w,
            new_pages: 0,
            private: &[],
            accounted: 0,
        })
        .unwrap();
    assert!(d.snapshot(|_| false).is_err());
    let ticket = d.lease(lease).unwrap().ticket().unwrap();
    d.release(lease).unwrap();
    assert!(d.snapshot(|_| true).is_err());
    d.finish(ticket, false).unwrap();
    assert_eq!(d.snapshot(|_| true).unwrap().count(), 2);

    let pin = d.pin_prefix(&keys, 1).unwrap();
    d.fail_region(RegionId(0));
    assert_eq!(d.page_count(), 0);
    assert!(d.snapshot(|_| true).is_err());
    assert_eq!(d.restore(&[]), Err(RestoreError::NotEmpty));
    d.unpin_prefix(pin).unwrap();
    assert_eq!(d.snapshot(|_| true).unwrap().count(), 0);
    d.restore(&[]).unwrap();
    d.check_invariants().unwrap();
}

#[test]
fn a_volatile_parent_excludes_an_otherwise_persistent_suffix() {
    let (mut d, a, _, w) = inventory();
    d.restore(&[
        component(1, None, 0, a, 1),
        component(1, None, 1, a, 1),
        component(2, Some(1), 0, a, 1),
        component(2, Some(1), 1, a, 1),
    ])
    .unwrap();
    let lease = d
        .admit(&Admit {
            keys: &[PageKey(1)],
            use_pages: 1,
            need: KindSet::new(),
            workspace: w,
            new_pages: 0,
            private: &[],
            accounted: 0,
        })
        .unwrap();
    let ticket = d.lease(lease).unwrap().ticket().unwrap();
    d.finish(ticket, true).unwrap();
    d.release(lease).unwrap();
    assert_eq!(d.pool_stats(w).used, 2);
    assert_eq!(d.pool_stats(a).used, 2);
    assert_eq!(d.snapshot(|_| true).unwrap().count(), 0);
    d.check_invariants().unwrap();
}
