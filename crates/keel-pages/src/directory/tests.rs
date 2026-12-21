//! Tree growth, splitting, deduplication and merging, checked against the
//! node structure directly.

use super::*;
use crate::{Coverage, Error, KindId, KindSet, LeaseId, PageKey, PoolId};

const KV: KindId = KindId(0);
const SWA: KindId = KindId(1);

/// A workspace with KV and SWA regions; with `chained`, it evicts into a
/// persistent host pool, otherwise it is the last pool.
fn setup(chained: bool) -> (Directory, PoolId) {
    let mut d = Directory::new(&[Coverage::EveryPage, Coverage::Boundary]);
    let wkv = d.add_region(KV, 64).unwrap();
    let wswa = d.add_region(SWA, 16).unwrap();
    let next = if chained {
        let hkv = d.add_region(KV, 64).unwrap();
        let hswa = d.add_region(SWA, 16).unwrap();
        Some(
            d.add_pool(&PoolSpec {
                class: PoolClass::Persistent,
                quotas: &[(hkv, 64), (hswa, 16)],
                next: None,
            })
            .unwrap(),
        )
    } else {
        None
    };
    let w = d
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(wkv, 64), (wswa, 16)],
            next,
        })
        .unwrap();
    (d, w)
}

/// `n` chained keys continuing `base`, distinguished by `tag`.
fn extend(base: &[PageKey], tag: u32, n: usize) -> Vec<PageKey> {
    let mut out = base.to_vec();
    let mut prev = base
        .last()
        .copied()
        .unwrap_or(PageKey(u128::from(tag) << 64));
    for i in 0..n {
        prev = prev.next(&[tag, i as u32], None);
        out.push(prev);
    }
    out
}

fn admit(
    d: &mut Directory,
    w: PoolId,
    keys: &[PageKey],
    use_pages: u32,
    new_pages: u32,
) -> LeaseId {
    d.admit(&Admit {
        keys,
        use_pages,
        need: KindSet::new(),
        workspace: w,
        new_pages,
        private: &[],
        accounted: 0,
    })
    .unwrap()
}

fn seal_all(d: &mut Directory, l: LeaseId, keys: &[PageKey]) {
    for &k in keys {
        d.seal(l, k, &[]).unwrap();
        d.check_invariants().unwrap();
    }
}

fn node_of(d: &Directory, key: PageKey) -> u32 {
    d.node_of_page(d.lookup(key).unwrap())
}

fn segment(d: &Directory, n: u32) -> (u32, u32) {
    (d.nodes[n as usize].start, d.end_depth(n))
}

#[test]
fn leaf_extent_preserves_base_prefix_and_unrelated_branches() {
    let (mut d, w) = setup(false);
    let unrelated = extend(&[], 9, 2);
    let keys = extend(&[], 10, 6);
    for path in [&unrelated, &keys] {
        let l = admit(&mut d, w, path, 0, path.len() as u32);
        seal_all(&mut d, l, path);
        d.release(l).unwrap();
    }
    let fork = extend(&keys[..4], 21, 2);
    let l = admit(&mut d, w, &fork, 4, 2);
    seal_all(&mut d, l, &fork[4..]);
    let slot = d.owner(keys[2], KV).unwrap();
    let r = slot.region();
    let g = d.exclude_extent(r, slot.index()..64).unwrap();
    assert_eq!(d.discard_extent(r, g - 1, 0, 64, 128), None);
    d.discard_extent(r, g, 0, 64, 128).unwrap();
    assert!(!d.extent_drained(r, g));
    d.release(l).unwrap();
    let mut cursor = 0;
    for _ in 0..64 {
        cursor = d.discard_extent(r, g, cursor, 4, 1).unwrap();
        d.check_invariants().unwrap();
        if d.extent_drained(r, g) {
            break;
        }
    }
    assert!(d.extent_drained(r, g));
    assert_eq!(d.query(&keys, KindSet::new()).usable, 2);
    assert_eq!(d.query(&unrelated, KindSet::new()).usable, 2);
    assert!(d.include_extent(r, g, true).is_some());
    let l = admit(&mut d, w, &keys, 2, 4);
    seal_all(&mut d, l, &keys[2..]);
    d.release(l).unwrap();
    d.check_invariants().unwrap();
}

#[test]
fn pruned_suffix_keeps_its_moving_slot_until_the_last_receipt() {
    for ok in [false, true] {
        let (mut d, w) = setup(false);
        let host = d.add_region(KV, 4).unwrap();
        let dst_pool = d
            .add_pool(&PoolSpec {
                class: PoolClass::Persistent,
                quotas: &[(host, 4)],
                next: None,
            })
            .unwrap();
        let keys = extend(&[], 17, 4);
        let lease = admit(&mut d, w, &keys, 0, 4);
        seal_all(&mut d, lease, &keys);
        d.release(lease).unwrap();
        let suffix = d.owner(keys[3], KV).unwrap();
        let region = suffix.region();
        let mut copies = vec![];
        d.evacuate_region(
            &Evacuate {
                region,
                dst_pool,
                cursor: suffix.index(),
                max_scan: 1,
                max_moves: 1,
                require_persistent_backup: true,
            },
            &mut copies,
        )
        .unwrap();
        assert_eq!(copies[0].src, suffix);
        let start = d.owner(keys[1], KV).unwrap().index();
        let g = d.exclude_extent(region, start..64).unwrap();
        d.discard_extent(region, g, 0, 64, 4).unwrap();
        assert_eq!(d.query(&keys, KindSet::new()).usable, 1);
        assert!(!d.extent_drained(region, g));
        assert!(d.include_extent(region, g, true).is_none());
        d.check_invariants().unwrap();
        d.finish(copies[0].ticket, ok).unwrap();
        assert!(d.extent_drained(region, g));
        assert_eq!(d.pool_stats(dst_pool).used, 0);
        assert_eq!(d.owner(keys[3], KV), None);
        d.check_invariants().unwrap();
    }
}

#[test]
fn excluded_cache_prefix_becomes_readable_only_after_evacuation() {
    let (mut d, workspace) = setup(true);
    let keys = extend(&[], 10, 3);
    let lease = admit(&mut d, workspace, &keys, 0, 3);
    seal_all(&mut d, lease, &keys);
    d.release(lease).unwrap();
    let slot = d.owner(keys[1], KV).unwrap();
    let region = slot.region();
    let generation = d
        .exclude_extent(region, slot.index()..slot.index() + 1)
        .unwrap();
    assert_eq!(d.query(&keys, KindSet::new()).usable, 1);
    assert!(matches!(d.pin_prefix(&keys, 3), Err(Error::NotCached)));
    assert!(matches!(
        d.pin_page_for_fork_where(keys[1], 0, |_, s| s == slot),
        Err(Error::NotCached)
    ));
    let mut copies = Vec::new();
    let req = Evacuate {
        region,
        dst_pool: d.pool_next(workspace).unwrap(),
        cursor: 0,
        max_scan: 64,
        max_moves: 8,
        require_persistent_backup: true,
    };
    let report = d.evacuate_extent(generation, req, &mut copies).unwrap();
    assert_eq!(report.moves, 1);
    assert_eq!(copies[0].src, slot);
    assert_eq!(d.include_extent(region, generation, true), None);
    let before = d.mutation_epoch();
    d.finish(copies[0].ticket, true).unwrap();
    assert!(d.mutation_epoch() > before);
    assert_eq!(d.query(&keys, KindSet::new()).usable, 3);
    assert_eq!(d.resident_chain_prefix(region, &keys), 1);
    assert_eq!(
        d.include_extent(region, generation, true),
        Some(generation + 1)
    );
    d.check_invariants().unwrap();
}

#[test]
fn excluded_extent_skips_recycled_and_fresh_slots_until_reader_and_transport_fence() {
    let (mut d, w) = setup(false);
    let old = admit(&mut d, w, &[], 0, 3);
    let id = d.lease(old).unwrap().table(KV).unwrap()[1].region();
    let generation = d.exclude_extent(id, 1..17).unwrap();
    assert!(!d.extent_drained(id, generation));
    assert_eq!(d.include_extent(id, generation, true), None);
    let before = d.mutation_epoch();
    d.release(old).unwrap();
    assert!(d.mutation_epoch() > before);
    assert_eq!(d.available(w, KV), 48);
    assert_eq!(d.pool_kind_quota(w, KV), 48);
    let next = admit(&mut d, w, &[], 0, 48);
    assert!(
        d.lease(next)
            .unwrap()
            .table(KV)
            .unwrap()
            .iter()
            .all(|s| !(1..17).contains(&s.index()))
    );
    d.check_invariants().unwrap();
    assert!(d.extent_drained(id, generation));
    assert_eq!(d.include_extent(id, generation, false), None);
    assert_eq!(d.include_extent(id, generation, true), Some(generation + 1));
    assert_eq!(d.include_extent(id, generation, true), None);
    d.release(next).unwrap();
    assert_eq!(d.available(w, KV), 64);
    d.check_invariants().unwrap();
}

#[test]
fn empty_closed_extension_preserves_the_usable_resident_path() {
    let (mut d, w) = setup(false);
    let keys = extend(&[], 73, 8);
    let l = admit(&mut d, w, &keys, 0, 4);
    seal_all(&mut d, l, &keys[..4]);
    d.release(l).unwrap();
    let r = d.owner(keys[0], KV).unwrap().region();
    let generation = d.exclude_extent(r, 8..64).unwrap();
    assert!(d.extent_drained(r, generation));
    assert_eq!(d.resident_chain_prefix(r, &keys), 4);
    let l = admit(&mut d, w, &keys, 4, 4);
    seal_all(&mut d, l, &keys[4..]);
    d.release(l).unwrap();
    assert_eq!(d.resident_chain_prefix(r, &keys), 8);
    assert_eq!(d.available(w, KV), 0);
    assert_eq!(d.query(&keys, KindSet::new()).usable, 8);
    assert!(d.include_extent(r, generation, false).is_none());
    d.check_invariants().unwrap();
}

#[test]
fn closed_extents_drain_independently_across_kinds() {
    let mut d = Directory::new(&[Coverage::EveryPage, Coverage::EveryPage]);
    let a = d.add_region(KV, 8).unwrap();
    let b = d.add_region(SWA, 8).unwrap();
    let w = d
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(a, 8), (b, 8)],
            next: None,
        })
        .unwrap();
    let keys = extend(&[], 25, 4);
    let l = admit(&mut d, w, &keys, 0, 4);
    seal_all(&mut d, l, &keys);
    d.release(l).unwrap();
    let first = d.owner(keys[1], KV).unwrap().index();
    let last = d.owner(keys[3], SWA).unwrap().index();
    let ga = d.exclude_extent(a, first..8).unwrap();
    let gb = d.exclude_extent(b, last..8).unwrap();
    assert_eq!(d.exclude_extent(b, last..8), Some(gb));
    d.check_invariants().unwrap();

    d.discard_extent(b, gb, 0, 8, 4).unwrap();
    assert!(d.extent_drained(b, gb));
    assert!(!d.extent_drained(a, ga));
    assert_eq!(d.query(&keys, KindSet::new()).usable, 1);
    assert!(matches!(d.pin_prefix(&keys, 2), Err(Error::NotCached)));
    d.check_invariants().unwrap();

    d.fail_region(b);
    d.check_invariants().unwrap();
    assert!(d.extent_drained(a, ga));
    assert!(matches!(d.restore(&[]), Err(RestoreError::NotEmpty)));
    assert!(d.include_extent(a, ga, true).is_some());
    d.check_invariants().unwrap();
}

#[test]
fn failure_while_draining_drops_the_excluded_copies() {
    let (mut d, w) = setup(false);
    let keys = extend(&[], 14, 3);
    let l = admit(&mut d, w, &keys, 0, 3);
    seal_all(&mut d, l, &keys);
    d.release(l).unwrap();
    let r = d.owner(keys[1], KV).unwrap().region();
    let generation = d.exclude_extent(r, 1..64).unwrap();
    assert!(!d.extent_drained(r, generation));
    d.fail_region(r);
    assert_eq!(d.query(&keys, KindSet::new()).usable, 0);
    assert!(d.include_extent(r, generation, true).is_none());
    d.check_invariants().unwrap();
}

#[test]
fn sealing_extends_a_leaf() {
    let (mut d, w) = setup(false);
    let a = extend(&[], 1, 4);
    let l = admit(&mut d, w, &a, 0, 4);
    seal_all(&mut d, l, &a);
    assert_eq!(d.node_count(), 1);
    assert_eq!(segment(&d, node_of(&d, a[0])), (0, 4));
    assert_eq!(d.query(&a, KindSet::new()).deepest, 4);
    assert!(d.has_continuation(a[1]));
    assert!(!d.has_continuation(a[3]));
}

#[test]
fn sealing_at_a_fork_adds_a_leaf() {
    let (mut d, w) = setup(false);
    let a = extend(&[], 1, 2);
    let b = extend(&[], 2, 1);
    let la = admit(&mut d, w, &a, 0, 2);
    seal_all(&mut d, la, &a);
    let lb = admit(&mut d, w, &b, 0, 1);
    seal_all(&mut d, lb, &b);
    // Two first pages: two children of the root.
    assert_eq!(d.node_count(), 2);
    assert_eq!(d.nodes[ROOT as usize].children.len(), 2);

    // A third request continues `a` past its end, a leaf: extended, no node.
    let a3 = extend(&a, 3, 1);
    d.release(la).unwrap();
    let lc = admit(&mut d, w, &a3, 2, 1);
    seal_all(&mut d, lc, &a3[2..]);
    assert_eq!(d.node_count(), 2);
    assert_eq!(segment(&d, node_of(&d, a3[2])), (0, 3));
}

#[test]
fn sealing_inside_a_segment_splits_it() {
    let (mut d, w) = setup(false);
    let a = extend(&[], 1, 4);
    let la = admit(&mut d, w, &a, 0, 4);
    seal_all(&mut d, la, &a);
    let n = node_of(&d, a[3]);
    d.release(la).unwrap();

    let c = extend(&a[..2], 9, 1);
    let lc = admit(&mut d, w, &c, 2, 1);
    seal_all(&mut d, lc, &c[2..]);
    assert_eq!(d.node_count(), 3);
    // The original node keeps its id and the lower half.
    assert_eq!(node_of(&d, a[3]), n);
    assert_eq!(segment(&d, n), (2, 4));
    let upper = d.nodes[n as usize].parent;
    assert_eq!(segment(&d, upper), (0, 2));
    assert_eq!(node_of(&d, a[0]), upper);
    assert_eq!(d.nodes[upper as usize].children.len(), 2);
    // The upper half inherits the pins of everything running through it.
    assert_eq!(d.nodes[upper as usize].pins, 1);
    assert_eq!(d.nodes[n as usize].pins, 0);
    assert_eq!(d.query(&a, KindSet::new()).deepest, 4);
    assert_eq!(d.query(&c, KindSet::new()).deepest, 3);
    d.release(lc).unwrap();
    d.check_invariants().unwrap();
}

#[test]
fn an_existing_key_becomes_another_copy() {
    let (mut d, w) = setup(false);
    let a = extend(&[], 1, 2);
    let la = admit(&mut d, w, &a, 0, 3);
    seal_all(&mut d, la, &a);

    // Another request writes the same two pages: copies, not new pages.
    let lb = admit(&mut d, w, &a, 0, 3);
    seal_all(&mut d, lb, &a);
    assert_eq!(d.page_count(), 2);
    assert_eq!(d.replicas(a[0]).unwrap().len(), 2);
    assert_eq!(
        d.owner(a[0], KV),
        Some(d.lease(lb).unwrap().table(KV).unwrap()[0])
    );
    assert_eq!(d.nodes[node_of(&d, a[1]) as usize].pins, 2);

    // B goes on from the leaf's end and extends it; A, now inside the
    // segment, writes something else and splits it.
    let b3 = extend(&a, 2, 1);
    seal_all(&mut d, lb, &b3[2..]);
    assert_eq!(d.node_count(), 1);
    let a3 = extend(&a, 3, 1);
    seal_all(&mut d, la, &a3[2..]);
    assert_eq!(d.node_count(), 3);

    // A key that is registered after a different page is refused.
    let other = extend(&[], 7, 1);
    let lo = admit(&mut d, w, &other, 0, 2);
    seal_all(&mut d, lo, &other);
    assert_eq!(d.seal(lo, a[1], &[]), Err(Error::ChainMismatch));
    for l in [la, lb, lo] {
        d.release(l).unwrap();
    }
    d.check_invariants().unwrap();
}

#[test]
fn slot_indices_cross_chunks_and_reuse_released_slots_first() {
    let mut d = Directory::new(&[Coverage::EveryPage]);
    let first = d.add_region(KV, 1).unwrap();
    let empty = d.add_region(KV, 0).unwrap();
    let r = d.add_region(KV, CHUNK + 2).unwrap();
    let w = d
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(r, CHUNK + 2)],
            next: None,
        })
        .unwrap();
    assert_eq!(d.add_region(KV, u32::MAX), Err(ConfigError::TooManySlots));
    assert_eq!(d.slot_state(SlotId::new(first, 1)), None);
    assert_eq!(d.slot_state(SlotId::new(empty, 0)), None);
    assert_eq!(d.slot_state(SlotId::new(r, CHUNK + 2)), None);

    let l = admit(&mut d, w, &[], 0, CHUNK + 1);
    let table = d.lease(l).unwrap().table(KV).unwrap();
    assert!(
        table
            .iter()
            .copied()
            .eq((0..=CHUNK).map(|i| SlotId::new(r, i)))
    );
    d.release(l).unwrap();
    let l = admit(&mut d, w, &[], 0, 2);
    assert_eq!(
        d.lease(l).unwrap().table(KV).unwrap(),
        [SlotId::new(r, CHUNK), SlotId::new(r, CHUNK - 1)]
    );
    assert_eq!(d.fail_region(r).leases_broken, 1);
    assert_eq!(
        d.slot_state(SlotId::new(r, CHUNK + 1)),
        Some(SlotState::Dead)
    );
    assert_eq!(d.slot_state(SlotId::new(first, 0)), Some(SlotState::Free));
    d.release(l).unwrap();
    d.check_invariants().unwrap();
}

#[test]
fn replicas_survive_region_failures_across_inline_and_spill() {
    let mut d = Directory::new(&[Coverage::EveryPage]);
    let keys = extend(&[], 1, 2);
    let mut regions = Vec::new();
    let mut readers = Vec::new();
    for _ in 0..8 {
        let r = d.add_region(KV, 2).unwrap();
        regions.push(r);
        let w = d
            .add_pool(&PoolSpec {
                class: PoolClass::Workspace,
                quotas: &[(r, 2)],
                next: None,
            })
            .unwrap();
        let l = admit(&mut d, w, &keys, 0, 2);
        seal_all(&mut d, l, &keys);
        readers.push(l);
    }
    let mut locations = Locations::new();
    // Removing a spill copy and then an inline copy exercises both removal
    // paths before the remaining copies fit inline again.
    regions.swap(0, 4);
    for failed in 0..regions.len() {
        let copies = regions.len() - failed;
        assert_eq!(d.locate(&keys, 0..2, &mut locations), 2);
        for (i, &key) in keys.iter().enumerate() {
            let mut replicas: Vec<_> = d.replicas(key).unwrap().collect();
            assert_eq!(replicas.len(), copies);
            assert_eq!(locations.page(i), replicas);
            replicas.sort_unstable();
            let mut expected: Vec<_> = regions[failed..]
                .iter()
                .map(|&r| SlotId::new(r, i as u32))
                .collect();
            expected.sort_unstable();
            assert_eq!(replicas, expected);
        }
        let out = d.fail_region(regions[failed]);
        assert_eq!(out.copies_lost, 2);
        d.check_invariants().unwrap();
    }
    assert_eq!(d.page_count(), 0);
    for l in readers {
        d.release(l).unwrap();
    }
    d.check_invariants().unwrap();
}

#[test]
fn a_split_makes_the_unpinned_lower_half_immediately_evictable() {
    let (mut d, w) = setup(false);
    let a = extend(&[], 1, 4);
    let lx = admit(&mut d, w, &a, 0, 4);
    seal_all(&mut d, lx, &a);
    d.release(lx).unwrap();

    let la = admit(&mut d, w, &a, 2, 0);
    let n = node_of(&d, a[0]);
    assert_eq!(d.leases[la.0 as u32 as usize].node, n);
    let b = extend(&a[..3], 2, 1);
    let lb = admit(&mut d, w, &b, 3, 1);
    seal_all(&mut d, lb, &b[3..]);
    assert_eq!(segment(&d, n), (3, 4));
    assert_eq!(d.leases[la.0 as u32 as usize].node, node_of(&d, a[0]));

    let reclaimed = d.reclaim(
        &Reclaim {
            pool: w,
            kind: KV,
            target_free: 60,
            max_nodes: 1,
        },
        &mut Vec::new(),
    );
    assert_eq!(reclaimed.pages_removed, 1);
    assert_eq!(d.query(&a, KindSet::new()).deepest, 3);
    assert_eq!(d.query(&b, KindSet::new()).deepest, 4);
    d.check_invariants().unwrap();
    d.release(la).unwrap();
    d.release(lb).unwrap();
    d.check_invariants().unwrap();
}

#[test]
fn a_split_redistributes_stopping_leases_by_depth() {
    let (mut d, w) = setup(false);
    let a = extend(&[], 1, 5);
    let initial = admit(&mut d, w, &a, 0, 5);
    seal_all(&mut d, initial, &a);
    d.release(initial).unwrap();

    let shallow = admit(&mut d, w, &a, 1, 0);
    let deep = admit(&mut d, w, &a, 4, 0);
    let at_split = admit(&mut d, w, &a, 3, 0);
    let b = extend(&a[..3], 2, 1);
    let fork = admit(&mut d, w, &b, 3, 1);
    seal_all(&mut d, fork, &b[3..]);
    let upper = node_of(&d, a[0]);
    let lower = node_of(&d, a[4]);
    assert_eq!(d.nodes[upper as usize].pins, 4);
    assert_eq!(d.nodes[lower as usize].pins, 1);
    for (l, n) in [(shallow, upper), (at_split, upper), (deep, lower)] {
        assert_eq!(d.leases[l.0 as u32 as usize].node, n);
    }
    for l in [at_split, deep, fork, shallow] {
        d.release(l).unwrap();
        d.check_invariants().unwrap();
    }
}

#[test]
fn boundary_components_truncate_the_usable_hit() {
    let (mut d, w) = setup(false);
    let a = extend(&[], 1, 4);
    let l = d
        .admit(&Admit {
            keys: &a,
            use_pages: 0,
            need: KindSet::new(),
            workspace: w,
            new_pages: 4,
            private: &[(SWA, 2)],
            accounted: 0,
        })
        .unwrap();
    let snaps = d.lease(l).unwrap().private().to_vec();
    d.seal(l, a[0], &[]).unwrap();
    d.seal(l, a[1], &snaps[..1]).unwrap();
    d.seal(l, a[2], &[]).unwrap();
    assert_eq!(d.seal(l, a[3], &snaps[..1]), Err(Error::NotPrivate));
    d.seal(l, a[3], &[]).unwrap();
    d.release(l).unwrap();
    d.check_invariants().unwrap();

    let need: KindSet = [SWA].into_iter().collect();
    assert_eq!(
        d.query(&a, need),
        Hit {
            deepest: 4,
            usable: 2,
        }
    );
    assert_eq!(
        d.query(&a, KindSet::new()),
        Hit {
            deepest: 4,
            usable: 4,
        }
    );
    // Admitting past the last boundary state is refused.
    let refuse = d.admit(&Admit {
        keys: &a,
        use_pages: 3,
        need,
        workspace: w,
        new_pages: 0,
        private: &[],
        accounted: 0,
    });
    assert_eq!(refuse.err(), Some(Error::NotCached));
    let ok = d
        .admit(&Admit {
            keys: &a,
            use_pages: 2,
            need,
            workspace: w,
            new_pages: 0,
            private: &[],
            accounted: 0,
        })
        .unwrap();
    // Everything is already in this workspace: nothing to load.
    let v = d.lease(ok).unwrap();
    assert!(v.loads().is_empty());
    assert_eq!(v.boundary(), &[(SWA, snaps[0])]);
    assert_eq!(v.table(KV).unwrap().len(), 2);
}

/// Builds `P = a[0..2]` with children `C1 = a[2]` and `C2 = b[2]`, leases
/// released in the order given.
fn fork(d: &mut Directory, w: PoolId) -> (Vec<PageKey>, Vec<PageKey>) {
    let a = extend(&[], 1, 3);
    let b = extend(&a[..2], 2, 1);
    let la = admit(d, w, &a, 0, 3);
    seal_all(d, la, &a);
    let lb = admit(d, w, &b, 2, 1);
    seal_all(d, lb, &b[2..]);
    d.release(la).unwrap();
    d.release(lb).unwrap();
    d.check_invariants().unwrap();
    assert_eq!(d.node_count(), 3);
    (a, b)
}

fn reclaim_one(d: &mut Directory, w: PoolId) -> Reclaimed {
    let mut moves = Vec::new();
    let r = d.reclaim(
        &Reclaim {
            pool: w,
            kind: KV,
            target_free: u32::MAX,
            max_nodes: 1,
        },
        &mut moves,
    );
    d.check_invariants().unwrap();
    assert!(moves.is_empty());
    r
}

#[test]
fn synchronous_reclaim_parks_nodes_in_eviction_order() {
    let (mut d, w) = setup(true);
    let a = extend(&[], 1, 1);
    let b = extend(&[], 2, 1);
    let mut old_slots = Vec::new();
    for keys in [&a, &b] {
        let l = admit(&mut d, w, keys, 0, 1);
        old_slots.push(d.lease(l).unwrap().table(KV).unwrap()[0]);
        seal_all(&mut d, l, keys);
        d.release(l).unwrap();
    }
    for _ in 0..3 {
        assert_eq!(d.sync_reclaim(w.0, KV, 64), 0);
        let stats = d.pool_stats(w);
        assert_eq!((stats.nodes, stats.parked, stats.used), (2, 2, 2));
        assert_eq!(d.member_node(d.pools[w.0 as usize].chain.tail), NONE);
        d.check_invariants().unwrap();
    }
    let mut moves = Vec::new();
    let r = d.reclaim(
        &Reclaim {
            pool: w,
            kind: KV,
            target_free: 64,
            max_nodes: 2,
        },
        &mut moves,
    );
    assert_eq!((r.nodes, r.moves), (2, 2));
    assert!(moves.iter().map(|m| m.src).eq(old_slots));
    assert_eq!(d.pool_stats(w).parked, 0);
    d.check_invariants().unwrap();
}

#[test]
fn a_parked_node_that_becomes_a_leaf_returns_to_the_tail() {
    let (mut d, w) = setup(true);
    let host = PoolId(0);
    let prefix = extend(&[], 1, 1);
    let l = admit(&mut d, w, &prefix, 0, 1);
    seal_all(&mut d, l, &prefix);
    d.release(l).unwrap();
    let req = |pool| Reclaim {
        pool,
        kind: KV,
        target_free: u32::MAX,
        max_nodes: 1,
    };
    let mut moves = Vec::new();
    d.reclaim(&req(w), &mut moves);
    let migration = moves.pop().unwrap().ticket;
    let mut failed = None;
    for tag in [2, 3] {
        let branch = extend(&prefix, tag, 1);
        let l = admit(&mut d, w, &branch, 1, 1);
        let view = d.lease(l).unwrap();
        failed = Some(view.table(KV).unwrap()[1].region());
        if let Some(t) = view.ticket() {
            d.finish(t, true).unwrap();
        }
        seal_all(&mut d, l, &branch[1..]);
        d.release(l).unwrap();
    }
    // The prefix moves into Host after both branches have been sealed.
    d.finish(migration, true).unwrap();
    assert_eq!(reclaim_one(&mut d, host).pages_removed, 0);
    assert_eq!(d.pool_stats(host).parked, 1);
    assert_eq!(reclaim_one(&mut d, host).nodes, 0);

    let other_kv = d.add_region(KV, 2).unwrap();
    let other = d
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(other_kv, 2)],
            next: Some(host),
        })
        .unwrap();
    let unrelated = extend(&[], 4, 1);
    let l = admit(&mut d, other, &unrelated, 0, 1);
    seal_all(&mut d, l, &unrelated);
    d.release(l).unwrap();
    d.reclaim(&req(other), &mut moves);
    d.finish(moves.pop().unwrap().ticket, true).unwrap();

    assert_eq!(d.fail_region(failed.unwrap()).pages_removed, 2);
    assert_eq!(d.pool_stats(host).parked, 0);
    assert_eq!(reclaim_one(&mut d, host).pages_removed, 1);
    assert_eq!(d.query(&prefix, KindSet::new()).deepest, 0);
    assert_eq!(d.query(&unrelated, KindSet::new()).deepest, 1);
}

#[test]
fn deleting_a_leaf_merges_its_parent_into_the_sibling() {
    let (mut d, w) = setup(false);
    let (a, b) = fork(&mut d, w);
    let c1 = node_of(&d, a[2]);
    let c2 = node_of(&d, b[2]);
    // `a` was released first, so its leaf is the oldest.
    assert_eq!(d.member_node(d.pools[w.0 as usize].chain.tail), c1);
    let r = reclaim_one(&mut d, w);
    assert_eq!(r.pages_removed, 1);
    assert_eq!(d.node_count(), 1);
    // The sibling keeps its id and now covers the parent's pages.
    assert_eq!(node_of(&d, a[0]), c2);
    assert_eq!(segment(&d, c2), (0, 3));
    // It took the parent's place at the head of the chain.
    assert_eq!(d.member_node(d.pools[w.0 as usize].chain.head), c2);
    assert_eq!(d.pools[w.0 as usize].chain.len, 1);
    assert_eq!(d.query(&b, KindSet::new()).deepest, 3);
    assert_eq!(d.query(&a, KindSet::new()).deepest, 2);

    // Unregistering the merged leaf empties the tree.
    let r = reclaim_one(&mut d, w);
    assert_eq!(r.pages_removed, 3);
    assert_eq!((d.node_count(), d.page_count()), (0, 0));
    assert_eq!(d.pool_stats(w).used, 0);
}

#[test]
fn a_lease_stopping_at_the_parent_delays_the_merge() {
    let (mut d, w) = setup(false);
    let (a, _) = fork(&mut d, w);
    let p = node_of(&d, a[0]);
    let c1 = node_of(&d, a[2]);
    // A lease that uses exactly the parent's pages and stops there.
    let l = admit(&mut d, w, &a, 2, 0);
    assert_eq!(d.nodes[p as usize].pins, 1);
    d.check_invariants().unwrap();

    // The parent is pinned, the leaves are not; `a`'s leaf is the tail.
    let r = reclaim_one(&mut d, w);
    assert_eq!(r.pages_removed, 1);
    assert_eq!(d.node_count(), 2);
    assert!(d.nodes[p as usize].pending);
    assert!(!d.nodes[c1 as usize].live);

    // Sealing a new page at the parent's end gives it a second child again.
    let a2 = extend(&a[..2], 5, 1);
    d.grow(l, 1).unwrap();
    seal_all(&mut d, l, &a2[2..]);
    assert!(!d.nodes[p as usize].pending);
    assert_eq!(d.node_count(), 3);
    d.release(l).unwrap();
    d.check_invariants().unwrap();
}

#[test]
fn the_delayed_merge_happens_on_release() {
    let (mut d, w) = setup(false);
    let (a, b) = fork(&mut d, w);
    let p = node_of(&d, a[0]);
    let c2 = node_of(&d, b[2]);
    let l = admit(&mut d, w, &a, 2, 0);
    reclaim_one(&mut d, w);
    assert!(d.nodes[p as usize].pending);
    d.release(l).unwrap();
    d.check_invariants().unwrap();
    assert_eq!(d.node_count(), 1);
    assert_eq!(node_of(&d, a[0]), c2);
}

#[test]
fn eviction_moves_down_the_chain_and_relinks_in_order() {
    let (mut d, w) = setup(true);
    let h = PoolId(0);
    let (a, b) = fork(&mut d, w);
    let mut moves = Vec::new();
    let r = d.reclaim(
        &Reclaim {
            pool: w,
            kind: KV,
            target_free: 64,
            max_nodes: 16,
        },
        &mut moves,
    );
    d.check_invariants().unwrap();
    // Three nodes, four pages, one ticket per node.
    assert_eq!((r.nodes, r.tickets, r.moves), (3, 3, 4));
    assert_eq!(d.pool_stats(w).evacuating, 4);
    let tickets: Vec<_> = moves.iter().map(|m| m.ticket).collect();
    for t in tickets {
        let _ = d.finish(t, true);
        d.check_invariants().unwrap();
    }
    assert_eq!(d.pool_stats(w).used, 0);
    assert_eq!(d.pool_stats(h).used, 4);
    assert_eq!(d.pool_stats(h).nodes, 3);
    // The leaves left first, so the parent is the most recent in the host pool.
    assert_eq!(
        d.member_node(d.pools[h.0 as usize].chain.head),
        node_of(&d, a[0])
    );

    // Using `b` again loads it back into the workspace.
    let l = admit(&mut d, w, &b, 3, 0);
    let loads = d.lease(l).unwrap().loads().to_vec();
    assert_eq!(loads.len(), 3);
    assert_eq!(loads.iter().map(|x| x.page).collect::<Vec<_>>(), [0, 1, 2]);
    let t = d.lease(l).unwrap().ticket().unwrap();
    d.finish(t, true).unwrap();
    assert_eq!(d.finish(t, true), Err(Error::UnknownTicket));
    d.release(l).unwrap();
    d.check_invariants().unwrap();
    assert_eq!(d.replicas(b[2]).unwrap().len(), 1);

    // Promotion transferred ownership, so the next eviction must copy back.
    assert_eq!(d.pool_stats(h).used, 1);
    moves.clear();
    let r = d.reclaim(
        &Reclaim {
            pool: w,
            kind: KV,
            target_free: 64,
            max_nodes: 16,
        },
        &mut moves,
    );
    d.check_invariants().unwrap();
    assert_eq!(r.moves, 3);
    for t in moves
        .iter()
        .map(|m| m.ticket)
        .collect::<std::collections::HashSet<_>>()
    {
        d.finish(t, true).unwrap();
    }
    assert_eq!(d.pool_stats(h).used, 4);
    assert_eq!(d.pool_stats(w).used, 0);
    d.check_invariants().unwrap();
}

#[test]
fn following_the_only_child_lets_the_waiting_parent_merge() {
    let (mut d, w) = setup(false);
    let (a, b) = fork(&mut d, w);
    let c2 = node_of(&d, b[2]);
    let l = admit(&mut d, w, &a, 2, 1);
    reclaim_one(&mut d, w);
    assert_eq!(d.node_count(), 2);
    // The lease writes the page its parent's remaining child starts with:
    // it now runs through that child, so nothing stops at the parent.
    seal_all(&mut d, l, &b[2..]);
    assert_eq!(d.node_count(), 1);
    assert_eq!(node_of(&d, a[0]), c2);
    assert_eq!(d.replicas(b[2]).unwrap().len(), 1);
    d.release(l).unwrap();
    d.check_invariants().unwrap();
}

#[test]
fn set_pool_next_validates_and_enables_eviction() {
    let mut d = Directory::new(&[Coverage::EveryPage]);
    let wr = d.add_region(KV, 8).unwrap();
    let w = d
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(wr, 8)],
            next: None,
        })
        .unwrap();
    let wr2 = d.add_region(KV, 8).unwrap();
    let w2 = d
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(wr2, 8)],
            next: None,
        })
        .unwrap();
    let p1r = d.add_region(KV, 8).unwrap();
    assert_eq!(
        d.add_pool(&PoolSpec {
            class: PoolClass::Persistent,
            quotas: &[(p1r, 8)],
            next: Some(w),
        }),
        Err(ConfigError::WorkspaceChain)
    );
    let p1 = d
        .add_pool(&PoolSpec {
            class: PoolClass::Persistent,
            quotas: &[(p1r, 8)],
            next: None,
        })
        .unwrap();
    let p2r = d.add_region(KV, 8).unwrap();
    let p2 = d
        .add_pool(&PoolSpec {
            class: PoolClass::Persistent,
            quotas: &[(p2r, 8)],
            next: None,
        })
        .unwrap();

    // Validation errors: unknown pool, workspace target, self-loop, and multi-hop cycle.
    assert_eq!(
        d.set_pool_next(PoolId(99), None),
        Err(ConfigError::UnknownPool(PoolId(99)))
    );
    assert_eq!(
        d.set_pool_next(w, Some(PoolId(99))),
        Err(ConfigError::UnknownPool(PoolId(99)))
    );
    assert_eq!(
        d.set_pool_next(w, Some(w2)),
        Err(ConfigError::WorkspaceChain)
    );
    assert_eq!(
        d.set_pool_next(p1, Some(w)),
        Err(ConfigError::WorkspaceChain)
    );
    assert_eq!(d.set_pool_next(p1, Some(p1)), Err(ConfigError::Cycle));

    // Link w -> p1 -> p2, then reject p2 -> p1 cycle.
    d.set_pool_next(p1, Some(p2)).unwrap();
    assert_eq!(d.pool_next(p1), Some(p2));
    assert_eq!(d.set_pool_next(p2, Some(p1)), Err(ConfigError::Cycle));
    d.set_pool_next(w, Some(p1)).unwrap();
    assert_eq!(d.pool_next(w), Some(p1));

    // Populate workspace before/after linking and verify reclaim moves pages into p1.
    let keys = extend(&[], 11, 3);
    let l = admit(&mut d, w, &keys, 0, 3);
    seal_all(&mut d, l, &keys);
    d.release(l).unwrap();

    let mut moves = Vec::new();
    let r = d.reclaim(
        &Reclaim {
            pool: w,
            kind: KV,
            target_free: 8,
            max_nodes: 8,
        },
        &mut moves,
    );
    d.check_invariants().unwrap();
    assert_eq!(r.moves, 3);
    for m in &moves {
        assert_eq!(m.dst.region(), p1r);
    }
    let ticket = moves[0].ticket;
    d.finish(ticket, true).unwrap();
    d.check_invariants().unwrap();
    assert_eq!(d.pool_stats(w).used, 0);
    assert_eq!(d.pool_stats(p1).used, 3);

    // Unlink p1 -> None after parking a node in p1 preserves invariants.
    d.set_pool_next(p1, None).unwrap();
    assert_eq!(d.pool_next(p1), None);
    d.check_invariants().unwrap();
}

#[test]
fn finishing_growth_checks_all_kinds_before_reserving_any_slot() {
    let mut d = Directory::new(&[Coverage::EveryPage, Coverage::EveryPage]);
    let kv = d.add_region(KV, 8).unwrap();
    let aux = d.add_region(SWA, 3).unwrap();
    let w = d
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(kv, 8), (aux, 3)],
            next: None,
        })
        .unwrap();
    let lease = admit(&mut d, w, &[], 0, 1);
    d.set_region_read_only(kv).unwrap();
    d.set_region_read_only(aux).unwrap();
    assert!(d.grow(lease, 1).is_err());
    assert!(d.grow_finishing(lease, 3).is_err());
    assert_eq!(d.pool_stats(w).used, 2);
    d.grow_finishing(lease, 1).unwrap();
    assert_eq!(d.pool_stats(w).used, 4);
    d.set_region_draining(aux, true).unwrap();
    assert!(d.grow_finishing(lease, 1).is_err());
    assert_eq!(d.pool_stats(w).used, 4);
    d.release(lease).unwrap();
    assert_eq!(d.pool_stats(w).used, 0);
    d.check_invariants().unwrap();
}

#[test]
fn bounded_reclaim_resumes_a_compressed_branch_after_partial_failure() {
    let (mut d, w) = setup(true);
    let keys = extend(&[], 101, 13);
    let lease = admit(&mut d, w, &keys, 0, 13);
    seal_all(&mut d, lease, &keys);
    d.release(lease).unwrap();
    let req = Reclaim {
        pool: w,
        kind: KV,
        target_free: 64,
        max_nodes: 64,
    };
    let reserve = |d: &mut Directory, n| {
        let mut moves = Vec::new();
        let r = d.reclaim_bounded(&req, None, n, &mut moves, &|_, _| true);
        assert_eq!((r.moves, r.tickets), (n, 1));
        d.check_invariants().unwrap();
        moves[0].ticket
    };
    let first = reserve(&mut d, 4);
    let second = reserve(&mut d, 4);
    d.finish(second, true).unwrap();
    d.finish(first, false).unwrap();
    d.check_invariants().unwrap();
    assert_eq!(d.pool_stats(w).used, 9);
    for n in [4, 4, 1] {
        let ticket = reserve(&mut d, n);
        d.finish(ticket, true).unwrap();
        d.check_invariants().unwrap();
    }
    assert_eq!(d.pool_stats(w).used, 0);
    assert_eq!(d.pool_stats(PoolId(0)).used, 13);
}

#[test]
fn reclaim_prefers_a_destination_on_the_source_host() {
    let mut d = Directory::new(&[Coverage::EveryPage]);
    let wr = d.add_region(KV, 8).unwrap();
    let near = d.add_region(KV, 4).unwrap();
    let far = d.add_region(KV, 64).unwrap();
    let p = d
        .add_pool(&PoolSpec {
            class: PoolClass::Persistent,
            quotas: &[(near, 4), (far, 64)],
            next: None,
        })
        .unwrap();
    let w = d
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(wr, 8)],
            next: Some(p),
        })
        .unwrap();
    let reclaim = |d: &mut Directory, tag: u32| {
        let keys = extend(&[], tag, 2);
        let l = admit(d, w, &keys, 0, 2);
        seal_all(d, l, &keys);
        d.release(l).unwrap();
        let mut moves = Vec::new();
        d.reclaim(
            &Reclaim {
                pool: w,
                kind: KV,
                target_free: 8,
                max_nodes: 8,
            },
            &mut moves,
        );
        d.finish(moves[0].ticket, true).unwrap();
        d.check_invariants().unwrap();
        moves.iter().map(|m| m.dst.region()).collect::<Vec<_>>()
    };
    // Untagged regions compete on free space alone.
    assert_eq!(reclaim(&mut d, 21), [far, far]);
    d.set_region_locality(wr, Some(1)).unwrap();
    d.set_region_locality(near, Some(1)).unwrap();
    d.set_region_locality(far, Some(2)).unwrap();
    assert_eq!(reclaim(&mut d, 22), [near, near]);
    d.set_region_locality(near, None).unwrap();
    assert_eq!(reclaim(&mut d, 23), [far, far]);
}

#[test]
fn pool_kind_quota_sums_live_regions_per_kind() {
    let mut d = Directory::new(&[Coverage::EveryPage, Coverage::Boundary]);
    let kv_a = d.add_region(KV, 64).unwrap();
    let kv_b = d.add_region(KV, 32).unwrap();
    let swa = d.add_region(KindId(1), 8).unwrap();
    let pool = d
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(kv_a, 60), (kv_b, 20), (swa, 8)],
            next: None,
        })
        .unwrap();

    assert_eq!(d.pool_kind_quota(pool, KV), 80);
    assert_eq!(d.pool_kind_quota(pool, KindId(1)), 8);
    assert_eq!(d.pool_kind_quota(PoolId(99), KV), 0);

    d.fail_region(kv_b);
    assert_eq!(d.pool_kind_quota(pool, KV), 60);
    assert_eq!(d.pool_kind_quota(pool, KindId(1)), 8);
}

#[test]
fn pin_prefix_blocks_eviction_and_unpin_restores_evictability() {
    let (mut d, w) = setup(false);
    let keys = extend(&[], 10, 4);

    assert_eq!(d.pin_prefix(&keys, 0), Err(Error::NotCached));
    assert_eq!(d.pin_prefix(&keys, 1), Err(Error::NotCached));

    let l = admit(&mut d, w, &[], 0, 4);
    seal_all(&mut d, l, &keys);
    d.release(l).unwrap();
    d.check_invariants().unwrap();

    let pin = d.pin_prefix(&keys, 4).unwrap();
    d.check_invariants().unwrap();

    // Pinned nodes cannot be evicted even under full-pool reclaim.
    let mut moves = Vec::new();
    let rec = d.reclaim(
        &Reclaim {
            pool: w,
            kind: KV,
            target_free: 64,
            max_nodes: 8,
        },
        &mut moves,
    );
    assert_eq!(rec.pages_removed, 0);
    assert_eq!(d.query(&keys, KindSet::new()).usable, 4);
    d.check_invariants().unwrap();

    // Unpinning returns the node to LRU so reclaim removes it, and double-unpin / stale handle fails.
    d.unpin_prefix(pin).unwrap();
    assert_eq!(d.unpin_prefix(pin), Err(Error::UnknownPin));
    d.check_invariants().unwrap();

    let pin2 = d.pin_prefix(&keys, 2).unwrap();
    assert_ne!(pin, pin2);
    assert_eq!(d.unpin_prefix(pin), Err(Error::UnknownPin));
    d.unpin_prefix(pin2).unwrap();
    d.check_invariants().unwrap();

    let rec = d.reclaim(
        &Reclaim {
            pool: w,
            kind: KV,
            target_free: 64,
            max_nodes: 8,
        },
        &mut moves,
    );
    assert_eq!(rec.pages_removed, 4);
    assert_eq!(d.query(&keys, KindSet::new()).usable, 0);
    d.check_invariants().unwrap();
}

#[test]
fn pin_prefix_survives_split_merge_and_fail_region() {
    let mut d = Directory::new(&[Coverage::EveryPage]);
    let r1 = d.add_region(KV, 32).unwrap();
    let w1 = d
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(r1, 32)],
            next: None,
        })
        .unwrap();
    let r2 = d.add_region(KV, 32).unwrap();
    let w2 = d
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(r2, 32)],
            next: None,
        })
        .unwrap();

    // Build a single 4-page segment [a0, a1, a2, a3] in w1.
    let a = extend(&[], 20, 4);
    let l1 = admit(&mut d, w1, &[], 0, 4);
    seal_all(&mut d, l1, &a);
    d.release(l1).unwrap();

    // Pin both depth 2 (inside segment) and depth 4 (end of segment).
    let pin_upper = d.pin_prefix(&a, 2).unwrap();
    let pin_lower = d.pin_prefix(&a, 4).unwrap();
    let seg_before = node_of(&d, a[3]);
    assert_eq!(d.nodes[seg_before as usize].pins, 2);
    d.check_invariants().unwrap();

    // Seal a diverging branch after a[1] -> splits segment into upper (0, 2] and lower (2, 4].
    let b = extend(&a[..2], 21, 1);
    let l2 = admit(&mut d, w1, &a, 2, 1);
    d.seal(l2, b[2], &[]).unwrap();
    d.check_invariants().unwrap();

    let upper = node_of(&d, a[1]);
    let lower = node_of(&d, a[3]);
    assert_ne!(upper, lower);
    assert_eq!(segment(&d, upper), (0, 2));
    assert_eq!(segment(&d, lower), (2, 4));
    // Upper holds pin_upper + pin_lower + l2; lower holds pin_lower only.
    assert_eq!(d.nodes[upper as usize].pins, 3);
    assert_eq!(d.nodes[lower as usize].pins, 1);

    // Release l2 and evict the diverging leaf b[2] -> upper now has 1 child (`lower`) and waits
    // in `pending = true` because `pin_upper` stops at `upper`.
    d.release(l2).unwrap();
    let mut moves = Vec::new();
    let rec = d.reclaim(
        &Reclaim {
            pool: w1,
            kind: KV,
            target_free: 32,
            max_nodes: 8,
        },
        &mut moves,
    );
    assert_eq!(rec.pages_removed, 1);
    assert!(d.nodes[upper as usize].pending);
    assert_eq!(d.nodes[upper as usize].pins, 2);
    assert_eq!(d.nodes[lower as usize].pins, 1);
    d.check_invariants().unwrap();

    // Unpinning `pin_upper` triggers merge(upper, lower) back into a single segment (0, 4].
    d.unpin_prefix(pin_upper).unwrap();
    d.check_invariants().unwrap();
    assert_eq!(node_of(&d, a[0]), node_of(&d, a[3]));
    assert_eq!(segment(&d, node_of(&d, a[3])), (0, 4));
    assert_eq!(d.nodes[node_of(&d, a[3]) as usize].pins, 1);

    // Copy a[0..2] into w2 so failing r1 truncates at depth 3 instead of wiping the whole tree:
    // pin at depth 2 survives truncation, while pin_lower at depth 4 is broken cleanly.
    let l3 = admit(&mut d, w2, &a, 2, 0);
    if let Some(t) = d.lease(l3).unwrap().ticket() {
        d.finish(t, true).unwrap();
    }
    d.release(l3).unwrap();
    let pin_survive = d.pin_prefix(&a, 2).unwrap();
    d.check_invariants().unwrap();

    let failed = d.fail_region(r1);
    assert_eq!(failed.pages_removed, 2);
    d.check_invariants().unwrap();
    assert_eq!(d.query(&a, KindSet::new()).usable, 2);

    // Broken pin unpins cleanly without underflowing; surviving pin unpins and frees remaining nodes.
    d.unpin_prefix(pin_lower).unwrap();
    d.check_invariants().unwrap();
    assert_eq!(d.nodes[node_of(&d, a[1]) as usize].pins, 1);
    d.unpin_prefix(pin_survive).unwrap();
    d.check_invariants().unwrap();
    assert_eq!(d.nodes[node_of(&d, a[1]) as usize].pins, 0);
}

#[test]
fn draining_region_and_dynamic_pool_expansion_preserve_invariants() {
    let mut d = Directory::new(&[Coverage::EveryPage]);
    let r_w = d.add_region(KV, 16).unwrap();
    let r_h1 = d.add_region(KV, 8).unwrap();
    let h = d
        .add_pool(&PoolSpec {
            class: PoolClass::Persistent,
            quotas: &[(r_h1, 8)],
            next: None,
        })
        .unwrap();
    let w = d
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(r_w, 16)],
            next: Some(h),
        })
        .unwrap();

    // Mark r_h1 draining before expanding h with a replacement region r_h2.
    d.set_region_draining(r_h1, true).unwrap();
    assert!(d.is_region_draining(r_h1));
    assert_eq!(d.available(h, KV), 0);
    assert_eq!(d.pool_kind_quota(h, KV), 0);

    let r_h2 = d.add_region(KV, 12).unwrap();
    d.add_pool_region(h, r_h2, 12).unwrap();
    assert_eq!(
        d.add_pool_region(h, r_h2, 1),
        Err(ConfigError::DuplicateRegion(r_h2))
    );
    assert_eq!(d.available(h, KV), 12);
    assert_eq!(d.pool_kind_quota(h, KV), 12);

    // Seed workspace and evict into h: all moves must land on r_h2, never r_h1.
    let keys = extend(&[], 42, 4);
    let l = admit(&mut d, w, &keys, 0, 4);
    for &k in &keys {
        d.seal(l, k, &[]).unwrap();
    }
    d.release(l).unwrap();
    let mut moves = Vec::new();
    let rec = d.reclaim(
        &Reclaim {
            pool: w,
            kind: KV,
            target_free: 16,
            max_nodes: 8,
        },
        &mut moves,
    );
    assert_eq!(rec.moves, 4);
    assert!(moves.iter().all(|m| m.dst.region() == r_h2));
    for t in moves
        .iter()
        .map(|m| m.ticket)
        .collect::<std::collections::HashSet<_>>()
    {
        d.finish(t, true).unwrap();
    }
    d.check_invariants().unwrap();
    assert_eq!(d.query(&keys, KindSet::new()).usable, 4);
}

#[test]
fn evacuation_moves_pinned_prefix_without_retaining_promoted_sources() {
    let mut d = Directory::new(&[Coverage::EveryPage]);
    let r_w1 = d.add_region(KV, 16).unwrap();
    let r_w2 = d.add_region(KV, 16).unwrap();
    let r_h1 = d.add_region(KV, 8).unwrap();
    let r_h2 = d.add_region(KV, 4).unwrap();
    let h = d
        .add_pool(&PoolSpec {
            class: PoolClass::Persistent,
            quotas: &[(r_h1, 8)],
            next: None,
        })
        .unwrap();
    let w1 = d
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(r_w1, 16)],
            next: Some(h),
        })
        .unwrap();
    let w2 = d
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(r_w2, 16)],
            next: Some(h),
        })
        .unwrap();

    // Branch A (3 pages) and Branch B (2 pages) seeded in w1, then evicted into r_h1.
    let a = extend(&[], 100, 3);
    let b = extend(&[], 200, 2);
    for seq in [&a, &b] {
        let l = admit(&mut d, w1, seq, 0, seq.len() as u32);
        for &k in seq {
            d.seal(l, k, &[]).unwrap();
        }
        d.release(l).unwrap();
    }
    let mut moves = Vec::new();
    let _ = d.reclaim(
        &Reclaim {
            pool: w1,
            kind: KV,
            target_free: 16,
            max_nodes: 8,
        },
        &mut moves,
    );
    for t in moves
        .iter()
        .map(|m| m.ticket)
        .collect::<std::collections::HashSet<_>>()
    {
        d.finish(t, true).unwrap();
    }
    d.check_invariants().unwrap();

    // Promote a[0] into w2 before draining the host.
    let l_w2 = admit(&mut d, w2, &a, 1, 0);
    if let Some(t) = d.lease(l_w2).unwrap().ticket() {
        d.finish(t, true).unwrap();
    }
    d.release(l_w2).unwrap();

    // Pin branch B (depth 2) while draining r_h1 into r_h2 (same pool horizontal evacuation).
    let pin_b = d.pin_prefix(&b, 2).unwrap();
    d.set_region_draining(r_h1, true).unwrap();
    d.add_pool_region(h, r_h2, 4).unwrap();

    // First pass with require_persistent_backup=false:
    // - a[0] no longer occupies r_h1,
    // - a[1], a[2] + b[0], b[1] = 4 moves fit into r_h2 (4 slots).
    moves.clear();
    let ev = d
        .evacuate_region(
            &Evacuate {
                region: r_h1,
                dst_pool: h,
                cursor: 0,
                max_scan: 16,
                max_moves: 16,
                require_persistent_backup: false,
            },
            &mut moves,
        )
        .unwrap();
    assert!(ev.done_pass);
    assert_eq!(ev.dropped_dedup, 0);
    assert_eq!(ev.moves, 4);
    assert!(
        moves
            .iter()
            .all(|m| m.src.region() == r_h1 && m.dst.region() == r_h2)
    );
    for t in moves
        .iter()
        .map(|m| m.ticket)
        .collect::<std::collections::HashSet<_>>()
    {
        d.finish(t, true).unwrap();
    }
    d.check_invariants().unwrap();

    // A prefix pin keeps the keys resident, without holding old physical addresses.
    d.unpin_prefix(pin_b).unwrap();
    d.check_invariants().unwrap();
    moves.clear();
    let ev2 = d
        .evacuate_region(
            &Evacuate {
                region: r_h1,
                dst_pool: h,
                cursor: 0,
                max_scan: 16,
                max_moves: 16,
                require_persistent_backup: true,
            },
            &mut moves,
        )
        .unwrap();
    assert!(ev2.done_pass);
    assert_eq!(ev2.moves, 0);
    assert_eq!(ev2.dropped_dedup, 0);
    d.check_invariants().unwrap();

    // Failing r_h1 now loses zero pages because everything survived on r_h2 + w2.
    let failed = d.fail_region(r_h1);
    assert_eq!(failed.copies_lost, 0);
    assert_eq!(failed.pages_removed, 0);
    d.check_invariants().unwrap();
    assert_eq!(d.query(&a, KindSet::new()).usable, 3);
    assert_eq!(d.query(&b, KindSet::new()).usable, 2);
}

#[test]
fn horizontal_evacuation_pauses_without_reclaiming_its_source() {
    let mut d = Directory::new(&[Coverage::EveryPage]);
    let src = d.add_region(KV, 2).unwrap();
    let dst = d.add_region(KV, 1).unwrap();
    let pool = d
        .add_pool(&PoolSpec {
            class: PoolClass::Persistent,
            quotas: &[(src, 2), (dst, 1)],
            next: None,
        })
        .unwrap();
    let keys = extend(&[], 42, 2);
    let copies = [0, 1].map(|i| Restored {
        span: None,
        slot: SlotId::new(src, i),
        key: keys[i as usize],
        prev: i.checked_sub(1).map(|j| keys[j as usize]),
        kind: KV,
        pool: Some(pool),
        stamp: None,
    });
    assert_eq!(d.restore(&copies).unwrap().pages, 2);
    d.set_region_draining(src, true).unwrap();
    let mut req = Evacuate {
        region: src,
        dst_pool: pool,
        cursor: 0,
        max_scan: 2,
        max_moves: 2,
        require_persistent_backup: true,
    };
    let mut moves = Vec::new();
    let ev = d.evacuate_region(&req, &mut moves).unwrap();
    assert_eq!(ev.blocked, Some(pool));
    assert_eq!(ev.next_cursor, 1);
    assert_eq!(ev.moves, 1);
    assert_eq!(d.query(&keys, KindSet::new()).usable, 2);
    d.check_invariants().unwrap();
    d.finish(moves[0].ticket, false).unwrap();
    assert_eq!(d.available(pool, KV), 1);
    let pin = d.pin_prefix(&keys, 2).unwrap();
    moves.clear();
    let ev = d.evacuate_region(&req, &mut moves).unwrap();
    assert_eq!(ev.blocked, Some(pool));
    d.finish(moves[0].ticket, true).unwrap();
    d.unpin_prefix(pin).unwrap();
    req.cursor = ev.next_cursor;
    let more = d.add_region(KV, 1).unwrap();
    d.add_pool_region(pool, more, 1).unwrap();
    moves.clear();
    assert!(d.evacuate_region(&req, &mut moves).unwrap().done_pass);
    d.finish(moves[0].ticket, true).unwrap();
    assert_eq!(d.fail_region(src).pages_removed, 0);
    d.check_invariants().unwrap();
}

#[test]
fn reclaim_completion_respects_pins_after_segment_split() {
    let (mut d, w) = setup(true);
    let keys = extend(&[], 55, 6);
    let l = admit(&mut d, w, &keys, 0, 6);
    seal_all(&mut d, l, &keys);
    d.release(l).unwrap();

    let mut moves = Vec::new();
    let r = d.reclaim(
        &Reclaim {
            pool: w,
            kind: KV,
            target_free: 64,
            max_nodes: 1,
        },
        &mut moves,
    );
    assert_eq!(r.tickets, 1);
    assert_eq!(r.moves, 6);
    let branch = extend(&keys[..3], 56, 1);
    let l = admit(&mut d, w, &branch, 3, 1);
    d.seal(l, branch[3], &[]).unwrap();
    d.finish(moves[0].ticket, true).unwrap();

    // Only the common prefix is still pinned by the new branch.
    for (i, &key) in keys.iter().enumerate() {
        assert_eq!(d.replicas(key).unwrap().len(), if i < 3 { 2 } else { 1 });
    }
    d.check_invariants().unwrap();
    d.release(l).unwrap();
    d.check_invariants().unwrap();
}

#[test]
fn resident_path_stops_at_an_evicted_interior_copy() {
    let (mut d, w) = setup(true);
    let keys = extend(&[], 42, 32);
    let l = admit(&mut d, w, &keys, 0, 32);
    seal_all(&mut d, l, &keys);
    d.release(l).unwrap();
    let region = d.owner(keys[0], KV).unwrap().region();
    assert_eq!(d.resident_chain_prefix(region, &keys), 32);

    // Move just the middle page to a second workspace while later pages
    // stay in the original region. The global chain remains complete.
    let other = d.add_region(KV, 32).unwrap();
    let dst = d
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(other, 32)],
            next: None,
        })
        .unwrap();
    let reader = admit(&mut d, w, &keys[..7], 7, 0);
    let second = admit(&mut d, dst, &keys[..8], 8, 0);
    let ticket = d.lease(second).unwrap().ticket().unwrap();
    d.finish(ticket, true).unwrap();
    d.release(second).unwrap();
    assert_eq!(d.query(&keys, KindSet::new()).deepest, 32);
    assert_eq!(d.owner(keys[31], KV).unwrap().region(), region);
    assert_eq!(d.resident_chain_prefix(region, &keys), 7);
    assert!(!d.replicas(keys[7]).unwrap().any(|s| s.region() == region));
    assert_eq!(d.resident_chain_prefix(other, &keys), 8);

    // An excluded reader hides the page even in the new owner's path.
    let slot = d.lease(reader).unwrap().table(KV).unwrap()[2];
    let g = d
        .exclude_extent(region, slot.index()..slot.index() + 1)
        .unwrap();
    assert!(d.replicas(keys[2]).is_none());
    assert_eq!(d.resident_chain_prefix(other, &keys), 0);
    assert_eq!(d.query(&keys, KindSet::new()).usable, 2);
    d.release(reader).unwrap();
    assert!(d.extent_drained(region, g));
    assert_eq!(d.resident_chain_prefix(other, &keys), 8);
    assert_eq!(d.resident_chain_prefix(region, &keys), 0);
    d.check_invariants().unwrap();
}

#[test]
fn closed_load_publishes_on_success_and_ticket_reuse_allows_joining() {
    let (mut d, source) = setup(false);
    let region = d.add_region(KV, 8).unwrap();
    let target = d
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(region, 8)],
            next: None,
        })
        .unwrap();
    let keys = extend(&[], 21, 2);
    let seed = admit(&mut d, source, &keys, 0, 2);
    seal_all(&mut d, seed, &keys);
    let first = admit(&mut d, target, &keys[..1], 1, 0);
    let ticket = d.lease(first).unwrap().ticket().unwrap();
    assert!(d.prefix_loading(target, &keys[..1]));
    d.close_load_to_joiners(ticket).unwrap();
    assert!(!d.prefix_loading(target, &keys[..1]));
    assert!(matches!(
        d.admit(&Admit {
            keys: &keys,
            use_pages: 2,
            need: KindSet::new(),
            workspace: target,
            new_pages: 0,
            private: &[],
            accounted: 0,
        }),
        Err(Error::NotCached)
    ));
    d.check_invariants().unwrap();
    d.finish(ticket, true).unwrap();
    let next = admit(&mut d, target, &keys, 2, 0);
    let next_ticket = d.lease(next).unwrap().ticket().unwrap();
    assert_eq!(d.lease(next).unwrap().loads().len(), 1);
    assert!(d.close_load_to_joiners(ticket).is_err());
    assert!(d.prefix_loading(target, &keys));
    let waiter = admit(&mut d, target, &keys, 2, 0);
    assert_eq!(d.lease(waiter).unwrap().loads()[0].ticket, next_ticket);
    d.finish(next_ticket, true).unwrap();
    for lease in [waiter, next, first, seed] {
        d.release(lease).unwrap();
    }
    d.check_invariants().unwrap();
}

#[test]
fn concurrent_promotions_keep_only_active_workspace_readers() {
    let (mut d, w1) = setup(true);
    let w2r = d.add_region(KV, 1).unwrap();
    let w2 = d
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(w2r, 1)],
            next: Some(PoolId(0)),
        })
        .unwrap();
    let keys = extend(&[], 300, 1);
    let key = keys[0];
    let init = admit(&mut d, w1, &keys, 0, 1);
    seal_all(&mut d, init, &keys);
    d.release(init).unwrap();
    let mut moves = Vec::new();
    d.reclaim(
        &Reclaim {
            pool: w1,
            kind: KV,
            target_free: 64,
            max_nodes: 1,
        },
        &mut moves,
    );
    d.finish(moves[0].ticket, true).unwrap();
    let src = moves[0].dst;
    let pin = d.pin_prefix(&keys, 1).unwrap();
    let a = admit(&mut d, w1, &keys, 1, 0);
    let b = admit(&mut d, w2, &keys, 1, 0);
    let slot_a = d.lease(a).unwrap().table(KV).unwrap()[0];
    let slot_b = d.lease(b).unwrap().table(KV).unwrap()[0];
    d.finish(d.lease(a).unwrap().ticket().unwrap(), true)
        .unwrap();
    assert_eq!(d.owner(key, KV), Some(slot_a));
    assert!(matches!(d.slot_state(src), Some(SlotState::Holds { .. })));
    d.finish(d.lease(b).unwrap().ticket().unwrap(), true)
        .unwrap();
    assert_eq!(d.owner(key, KV), Some(slot_b));
    assert_eq!(d.slot_state(src), Some(SlotState::Free));
    d.check_invariants().unwrap();
    d.retain_workspace(a).unwrap();
    d.release(b).unwrap();
    assert_eq!(d.owner(key, KV), Some(slot_a));
    assert_eq!(d.slot_state(slot_b), Some(SlotState::Free));
    d.release(a).unwrap();
    d.unpin_prefix(pin).unwrap();
    assert_eq!(d.replicas(key).unwrap().count(), 1);
    d.check_invariants().unwrap();
}

#[test]
fn frontier_fork_retains_the_exact_source_until_dma_completion() {
    let (mut d, w) = setup(true);
    let keys = extend(&[], 402, 1);
    let lease = admit(&mut d, w, &keys, 0, 1);
    d.seal(lease, keys[0], &[]).unwrap();
    d.release(lease).unwrap();
    let inc = d.page_incarnation(keys[0]).unwrap();
    let (pin, copies) = d.pin_page_for_fork(keys[0], inc).unwrap();
    let src = copies[0].1;
    d.set_region_draining(src.region(), true).unwrap();
    let mut moves = Vec::new();
    d.evacuate_region(
        &Evacuate {
            region: src.region(),
            dst_pool: PoolId(0),
            cursor: 0,
            max_scan: 64,
            max_moves: 1,
            require_persistent_backup: false,
        },
        &mut moves,
    )
    .unwrap();
    assert_eq!(moves.len(), 1);
    d.finish(moves[0].ticket, true).unwrap();
    assert_ne!(d.owner(keys[0], KV), Some(src));
    assert_ne!(d.slot_state(src), Some(SlotState::Free));
    assert!(d.region_in_use(src.region()));
    d.check_invariants().unwrap();
    d.unpin_prefix(pin).unwrap();
    assert!(!d.region_in_use(src.region()));
    assert_eq!(d.slot_state(src), Some(SlotState::Free));
    d.check_invariants().unwrap();
}

#[test]
fn evacuation_adopts_live_reader_and_retires_the_draining_source() {
    let (mut d, w1) = setup(true);
    let r2 = d.add_region(KV, 1).unwrap();
    let w2 = d
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(r2, 1)],
            next: Some(PoolId(0)),
        })
        .unwrap();
    let keys = extend(&[], 301, 1);
    let first = admit(&mut d, w1, &keys, 0, 1);
    seal_all(&mut d, first, &keys);
    let second = admit(&mut d, w2, &keys, 0, 1);
    seal_all(&mut d, second, &keys);
    d.release(second).unwrap();
    d.set_region_draining(r2, true).unwrap();
    let mut moves = Vec::new();
    let progress = d
        .evacuate_region(
            &Evacuate {
                region: r2,
                dst_pool: PoolId(0),
                cursor: 0,
                max_scan: 1,
                max_moves: 1,
                require_persistent_backup: false,
            },
            &mut moves,
        )
        .unwrap();
    assert!(moves.is_empty());
    assert_eq!(progress.dropped_dedup, 1);
    assert_eq!(
        d.owner(keys[0], KV),
        Some(d.lease(first).unwrap().table(KV).unwrap()[0])
    );
    d.release(first).unwrap();
    assert_eq!(d.pool_stats(w2).used, 0);
    d.check_invariants().unwrap();
}

#[test]
fn failure_restores_lru_membership_to_the_only_remaining_dma_reader() {
    let (mut d, src) = setup(true);
    let mut workspace = || {
        let r = d.add_region(KV, 1).unwrap();
        let w = d
            .add_pool(&PoolSpec {
                class: PoolClass::Workspace,
                quotas: &[(r, 1)],
                next: Some(PoolId(0)),
            })
            .unwrap();
        (r, w)
    };
    let (_, loading) = workspace();
    let (failed, winner) = workspace();
    let keys = extend(&[], 311, 1);
    let first = admit(&mut d, src, &keys, 0, 1);
    seal_all(&mut d, first, &keys);
    let initial = d.owner(keys[0], KV).unwrap();
    d.release(first).unwrap();

    let l = admit(&mut d, loading, &keys, 1, 0);
    let t = d.lease(l).unwrap().ticket().unwrap();
    d.release(l).unwrap();
    let writer = admit(&mut d, winner, &keys, 0, 1);
    seal_all(&mut d, writer, &keys);
    d.release(writer).unwrap();
    let req = Reclaim {
        pool: src,
        kind: KV,
        target_free: 64,
        max_nodes: 1,
    };
    let mut moves = Vec::new();
    assert_eq!(d.reclaim(&req, &mut moves).moves, 0);
    assert_eq!(d.fail_region(failed).pages_removed, 0);
    d.finish(t, false).unwrap();
    d.check_invariants().unwrap();
    assert_eq!(d.owner(keys[0], KV), Some(initial));
    assert_eq!(d.reclaim(&req, &mut moves).moves, 1);
}

#[test]
fn exhausted_handle_generation_never_aliases_a_new_lease() {
    let (mut d, w) = setup(false);
    let lease = admit(&mut d, w, &[], 0, 1);
    d.release(lease).unwrap();
    d.leases[lease.0 as u32 as usize].generation = u32::MAX - 1;
    let last = admit(&mut d, w, &[], 0, 1);
    assert_eq!(last.0 >> 32, u64::from(u32::MAX));
    d.release(last).unwrap();
    let new = admit(&mut d, w, &[], 0, 1);
    assert_ne!(new.0 as u32, last.0 as u32);
    assert_eq!(d.release(lease), Err(Error::UnknownLease));
    assert_eq!(d.release(last), Err(Error::UnknownLease));
    d.release(new).unwrap();
    assert!(d.quiescent());
    d.check_invariants().unwrap();
}

#[test]
fn replacement_reuses_partial_chunks_during_unrelated_loads() {
    let (mut d, w) = setup(false);
    let keys = extend(&[], 70, 2);
    let writer = admit(&mut d, w, &keys, 0, 2);
    d.seal(writer, keys[0], &[]).unwrap();
    let table = d.lease(writer).unwrap().table(KV).unwrap().to_vec();

    let slots = CHUNK + 1;
    let mut retired = d.add_region(KV, slots).unwrap();
    let base = d.regions[retired.0 as usize].base;
    let neighbor = d.add_region(KV, 2).unwrap();
    let remote = d
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(neighbor, 2)],
            next: None,
        })
        .unwrap();
    let reader = admit(&mut d, remote, &keys, 1, 0);
    let ticket = d.lease(reader).unwrap().ticket().unwrap();
    let entries = d.objects.entries.len();
    let chunks = d.objects.chunks.len();
    for tag in 100..164 {
        let pool = d
            .add_pool(&PoolSpec {
                class: PoolClass::Workspace,
                quotas: &[(retired, slots)],
                next: None,
            })
            .unwrap();
        let other = extend(&[], tag, 1);
        let lease = admit(&mut d, pool, &other, 0, 1);
        d.seal(lease, other[0], &[]).unwrap();
        d.release(lease).unwrap();
        assert_eq!(d.fail_region(retired).pages_removed, 1);
        assert!(!d.quiescent());
        let fresh = d.add_region_recycling(KV, slots).unwrap();
        assert_eq!(d.regions[fresh.0 as usize].base, base);
        assert_eq!(d.objects.entries.len(), entries);
        assert_eq!(d.objects.chunks.len(), chunks);
        assert_eq!(d.slot_state(SlotId::new(retired, 0)), None);
        assert_eq!(d.slot_id(base + CHUNK), SlotId::new(fresh, CHUNK));
        assert_eq!(d.available(pool, KV), 0);
        assert_eq!(d.owner(keys[0], KV), Some(table[0]));
        assert_eq!(d.lease(writer).unwrap().table(KV).unwrap(), table);
        d.check_invariants().unwrap();
        retired = fresh;
    }
    assert!(d.finish_checked(ticket, true).unwrap());
    d.seal(writer, keys[1], &[]).unwrap();
    d.release(reader).unwrap();
    d.release(writer).unwrap();
    assert_eq!(d.query(&keys, KindSet::new()).usable, 2);
    d.check_invariants().unwrap();
}

#[test]
fn replacement_skips_a_failed_region_with_a_fork_reader() {
    let (mut d, w) = setup(false);
    let older = RegionId(0);
    let newer = d.add_region(KV, 64).unwrap();
    d.fail_region(older);
    d.add_pool_region(w, newer, 64).unwrap();
    let writer = admit(&mut d, w, &[], 0, 1);
    d.seal(writer, PageKey(1), &[]).unwrap();
    d.release(writer).unwrap();
    let (pin, copies) = d.pin_page_for_fork(PageKey(1), 0).unwrap();
    let slot = copies[0].1;
    assert_eq!(slot.region(), newer);
    d.fail_region(newer);
    let entries = d.objects.entries.len();
    d.add_region_recycling(KV, 64).unwrap();
    assert_eq!(d.slot_state(SlotId::new(older, 0)), None);
    assert_eq!(d.slot_state(slot), Some(SlotState::Dead));
    d.check_invariants().unwrap();
    d.unpin_prefix(pin).unwrap();
    d.add_region_recycling(KV, 64).unwrap();
    assert_eq!(d.slot_state(slot), None);
    assert_eq!(d.objects.entries.len(), entries);
    d.check_invariants().unwrap();
}

#[test]
fn replacement_waits_for_sealed_boundary_reader() {
    let (mut d, w) = setup(false);
    let writer = d
        .admit(&Admit {
            keys: &[],
            use_pages: 0,
            need: KindSet::new(),
            workspace: w,
            new_pages: 1,
            private: &[(SWA, 1)],
            accounted: 0,
        })
        .unwrap();
    let boundary = d.lease(writer).unwrap().private()[0];
    d.seal(writer, PageKey(1), &[boundary]).unwrap();
    let base = d.regions[boundary.region().0 as usize].base;
    d.fail_region(boundary.region());
    let during = d.add_region_recycling(SWA, 16).unwrap();
    assert_ne!(d.regions[during.0 as usize].base, base);
    d.release(writer).unwrap();
    let fresh = d.add_region_recycling(SWA, 16).unwrap();
    assert_eq!(d.regions[fresh.0 as usize].base, base);
    d.check_invariants().unwrap();
}

#[test]
fn replacement_never_aliases_failed_slots_or_outstanding_leases() {
    let (mut d, workspace) = setup(false);
    let old = RegionId(0);
    let lease = admit(&mut d, workspace, &[], 0, 1);
    d.fail_region(old);
    let during = d.add_region_recycling(KV, 64).unwrap();
    assert_ne!(d.regions[during.0 as usize].base, d.regions[0].base);
    d.check_invariants().unwrap();
    d.release(lease).unwrap();
    let entries = d.objects.entries.len();
    let mut retired = old;
    for _ in 0..64 {
        let fresh = d.add_region_recycling(KV, 64).unwrap();
        assert_ne!(fresh, retired);
        assert_eq!(d.slot_state(SlotId::new(retired, 0)), None);
        assert_eq!(d.slot_state(SlotId::new(fresh, 0)), Some(SlotState::Free));
        assert_eq!(d.objects.entries.len(), entries);
        d.check_invariants().unwrap();
        d.fail_region(fresh);
        retired = fresh;
    }
}

#[test]
fn load_only_fences_the_selected_backup_after_binding() {
    let (mut d, w) = setup(true);
    let keys = extend(&[], 22, 2);
    let l = admit(&mut d, w, &keys, 0, 2);
    seal_all(&mut d, l, &keys);
    d.release(l).unwrap();
    let owner = d.owner(keys[0], KV).unwrap();
    let mut moves = Vec::new();
    d.migrate_reachable(
        &Evacuate {
            region: owner.region(),
            dst_pool: PoolId(0),
            cursor: 0,
            max_scan: 64,
            max_moves: 64,
            require_persistent_backup: false,
        },
        &MigrationOptions {
            copy: true,
            ..Default::default()
        },
        &mut moves,
        &|_, _| true,
    )
    .unwrap();
    assert_eq!(moves.len(), 2);
    d.finish(moves[0].ticket, true).unwrap();
    let backup = moves[0].dst;
    let (pin, selected) = d
        .pin_page_for_fork_where(keys[0], 0, |_, slot| slot.region() == backup.region())
        .unwrap();
    assert_eq!(selected.len(), 1);
    assert!(!d.region_in_use(owner.region()) && d.region_in_use(backup.region()));
    d.unpin_prefix(pin).unwrap();
    let other = d.add_region(KV, 2).unwrap();
    let w2 = d
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(other, 2)],
            next: None,
        })
        .unwrap();
    let l = admit(&mut d, w2, &keys, 2, 0);
    let ticket = d.lease(l).unwrap().ticket().unwrap();
    assert!(d.lease(l).unwrap().has_alternate_sources());
    assert_eq!(
        d.bind_load_sources(ticket, [moves[0].src, backup]),
        Err(Error::NotCached)
    );
    assert!(d.region_in_use(owner.region()) && d.region_in_use(backup.region()));
    d.bind_load_sources(ticket, moves.iter().map(|m| m.dst))
        .unwrap();
    assert!(!d.lease(l).unwrap().has_alternate_sources());
    assert!(!d.region_in_use(owner.region()));
    assert!(d.region_in_use(backup.region()) && d.region_in_use(other));
    d.check_invariants().unwrap();
    d.release(l).unwrap();
    assert!(d.region_in_use(backup.region()));
    d.finish(ticket, false).unwrap();
    assert!(!d.region_in_use(backup.region()) && !d.region_in_use(other));
    d.check_invariants().unwrap();
}

#[test]
fn replication_respects_budget_and_preserves_independent_eviction_and_failover() {
    let (mut d, w) = setup(true);
    let keys = extend(&[], 22, 3);
    let l = admit(&mut d, w, &keys, 0, 3);
    for &key in &keys {
        d.seal(l, key, &[]).unwrap();
    }
    d.release(l).unwrap();

    let owner = d.owner(keys[0], KV).unwrap();
    let host = PoolId(0);
    let req = Evacuate {
        region: owner.region(),
        dst_pool: host,
        cursor: 0,
        max_scan: 64,
        max_moves: 64,
        require_persistent_backup: false,
    };
    let mut options = MigrationOptions {
        copy: true,
        slot_bytes: 64,
        max_bytes: 127,
        ..Default::default()
    };
    let mut moves = Vec::new();
    let st = d
        .migrate_reachable(&req, &options, &mut moves, &|_, _| true)
        .unwrap();
    assert_eq!(
        (st.moves, st.scheduled_bytes, st.waiting_bytes),
        (1, 64, Some(64))
    );
    assert_eq!(d.replicas(keys[0]).unwrap().count(), 1);
    d.finish(moves[0].ticket, false).unwrap();
    assert_eq!(d.available(host, KV), 64);
    options.max_bytes = 3 * 64;
    moves.clear();
    let st = d
        .migrate_reachable(&req, &options, &mut moves, &|_, _| true)
        .unwrap();
    assert_eq!(st.moves, 3);
    assert!(d.finish_checked(moves[0].ticket, true).unwrap());
    assert_eq!(d.owner(keys[0], KV), Some(owner));
    assert_eq!(d.replicas(keys[0]).unwrap().count(), 2);
    let st = d
        .migrate_reachable(&req, &options, &mut moves, &|_, _| true)
        .unwrap();
    assert_eq!((st.moves, st.already_present), (0, 3));
    d.check_invariants().unwrap();
    let st = d.reclaim(
        &Reclaim {
            pool: host,
            kind: KV,
            target_free: 64,
            max_nodes: 16,
        },
        &mut Vec::new(),
    );
    assert_eq!(st.freed, 3);
    assert_eq!(d.owner(keys[0], KV), Some(owner));
    assert_eq!(d.replicas(keys[0]).unwrap().count(), 1);

    moves.clear();
    d.migrate_reachable(&req, &options, &mut moves, &|_, _| true)
        .unwrap();
    d.finish(moves[0].ticket, true).unwrap();
    assert_eq!(d.fail_region(owner.region()).pages_removed, 0);
    assert_eq!(d.owner(keys[0], KV), Some(moves[0].dst));
    d.check_invariants().unwrap();
}

#[test]
fn owner_eviction_can_adopt_a_backup_without_issuing_a_transfer() {
    for discard in [false, true] {
        adopt_backup(discard);
    }
}

fn adopt_backup(discard: bool) {
    let (mut d, w) = setup(true);
    if discard {
        d.test_tick = Some(0);
        d.set_eviction_policy(Some(Box::new(
            crate::IdleExpiration::new(std::time::Duration::from_nanos(1)).unwrap(),
        )));
    }
    let keys = extend(&[], 40, 1);
    let lease = admit(&mut d, w, &keys, 0, 1);
    d.seal(lease, keys[0], &[]).unwrap();
    d.release(lease).unwrap();
    let req = Evacuate {
        region: d.owner(keys[0], KV).unwrap().region(),
        dst_pool: PoolId(0),
        cursor: 0,
        max_scan: 32,
        max_moves: 1,
        require_persistent_backup: true,
    };
    let mut moves = Vec::new();
    d.migrate_reachable(
        &req,
        &MigrationOptions {
            copy: true,
            ..Default::default()
        },
        &mut moves,
        &|_, _| true,
    )
    .unwrap();
    d.finish(moves[0].ticket, true).unwrap();
    let dest = moves[0].dst;
    moves.clear();
    d.test_tick = Some(1);
    let result = d.reclaim(
        &Reclaim {
            pool: w,
            kind: KV,
            target_free: 64,
            max_nodes: 4,
        },
        &mut moves,
    );
    assert!(moves.is_empty());
    assert_eq!(result.freed, 1);
    assert_eq!(d.owner(keys[0], KV), Some(dest));
    assert_eq!(d.eviction_stats(w).discard_redundant, u64::from(discard));
    d.check_invariants().unwrap();
}

#[test]
fn replication_does_not_publish_a_lost_target() {
    let (mut d, w) = setup(true);
    let keys = extend(&[], 33, 1);
    let l = admit(&mut d, w, &keys, 0, 1);
    d.seal(l, keys[0], &[]).unwrap();
    d.release(l).unwrap();
    let src = d.owner(keys[0], KV).unwrap();
    let req = Evacuate {
        region: src.region(),
        dst_pool: PoolId(0),
        cursor: 0,
        max_scan: 4,
        max_moves: 1,
        require_persistent_backup: true,
    };
    let mut moves = Vec::new();
    d.migrate_reachable(
        &req,
        &MigrationOptions {
            copy: true,
            ..Default::default()
        },
        &mut moves,
        &|_, _| true,
    )
    .unwrap();
    let target = moves[0].dst.region();
    let base = d.regions[target.0 as usize].base;
    d.fail_region(target);
    let during = d.add_region_recycling(KV, 64).unwrap();
    assert_ne!(d.regions[during.0 as usize].base, base);
    assert!(!d.finish_checked(moves[0].ticket, true).unwrap());
    let fresh = d.add_region_recycling(KV, 64).unwrap();
    assert_eq!(d.regions[fresh.0 as usize].base, base);
    assert_eq!(d.replicas(keys[0]).unwrap().count(), 1);
    assert_eq!(d.owner(keys[0], KV), Some(src));
    d.check_invariants().unwrap();
}

#[test]
fn seal_range_canonical_first_writer_incarnation_and_idempotent_replay() {
    let (mut d, w) = setup(false);
    let a = extend(&[], 10, 4);

    // Writer 1 seals a[0..3] via canonical seal_range.
    let l1 = admit(&mut d, w, &a, 0, 4);
    let batch1 = [(a[0], &[][..]), (a[1], &[][..]), (a[2], &[][..])];
    let p1 = d.seal_range(l1, 0, None, None, &batch1, true);
    assert_eq!(p1.depth, 3);
    assert_eq!(p1.key, Some(a[2]));
    assert!(p1.incarnation > 0);
    assert_eq!(p1.rejected_at, None);

    let inc0 = d.page_incarnation(a[0]).unwrap();
    let inc1 = d.page_incarnation(a[1]).unwrap();
    let inc2 = d.page_incarnation(a[2]).unwrap();
    assert!(inc0 > 0 && inc1 > inc0 && inc2 > inc1);
    assert_eq!(d.page_parent_incarnation(a[0]), Some(0));
    assert_eq!(d.page_parent_incarnation(a[1]), Some(inc0));
    assert_eq!(d.page_parent_incarnation(a[2]), Some(inc1));

    // Duplicate identical batch from Writer 1 is idempotent.
    let dup = d.seal_range(l1, 0, None, None, &batch1, true);
    assert_eq!(dup, p1);

    // Gap (start_depth > cur_depth) cannot advance the chain.
    let gap = d.seal_range(l1, 4, Some(a[2]), Some(inc2), &[(a[3], &[][..])], true);
    assert_eq!(gap.depth, 3);
    assert_eq!(gap.rejected_at, Some((4, SealReject::Gap)));

    // Predecessor mismatch and replay conflict are rejected without mutating state.
    let bad_pred = d.seal_range(l1, 3, Some(a[1]), None, &[(a[3], &[][..])], true);
    assert_eq!(
        bad_pred.rejected_at,
        Some((3, SealReject::PredecessorMismatch))
    );
    let bad_inc = d.seal_range(l1, 3, Some(a[2]), Some(inc2 + 99), &[(a[3], &[][..])], true);
    assert_eq!(
        bad_inc.rejected_at,
        Some((3, SealReject::PredecessorMismatch))
    );
    let replay_conflict = d.seal_range(l1, 1, Some(a[0]), Some(inc0), &[(a[3], &[][..])], true);
    assert_eq!(
        replay_conflict.rejected_at,
        Some((1, SealReject::ReplayConflict))
    );

    // Writer 2 (independent writer) shares a[0] and independently computes a[1], a[2], a[3].
    // Canonical first-writer policy keeps Writer 1's version of a[1], does NOT attach
    // Writer 2's unverified slots as extra replicas, and blocks Writer 2 from publishing past conflict.
    let l2 = admit(&mut d, w, &a, 1, 3);
    let copies_before = d.replicas(a[1]).unwrap().count();
    let owner_before = d.owner(a[1], KV).unwrap();
    let p2 = d.seal_range(
        l2,
        1,
        Some(a[0]),
        Some(inc0),
        &[(a[1], &[][..]), (a[2], &[][..]), (a[3], &[][..])],
        true,
    );
    assert_eq!(p2.depth, 1);
    assert_eq!(p2.key, Some(a[0]));
    assert_eq!(p2.incarnation, inc0);
    assert_eq!(p2.rejected_at, Some((1, SealReject::CanonicalConflict)));
    assert_eq!(d.replicas(a[1]).unwrap().count(), copies_before);
    assert_eq!(d.owner(a[1], KV).unwrap(), owner_before);
    assert!(d.lease(l2).unwrap().conflicted());
    assert!(!d.lease(l2).unwrap().broken());

    // Losing writer cannot publish dependent pages even under a fresh branch key.
    let branch = extend(&a[..1], 77, 1);
    let p2_after = d.seal_range(l2, 1, Some(a[0]), Some(inc0), &[(branch[1], &[][..])], true);
    assert_eq!(
        p2_after.rejected_at,
        Some((1, SealReject::CanonicalConflict))
    );
    assert!(d.page_incarnation(branch[1]).is_none());

    // Losing writer can still grow and finish privately, releasing all its private slots cleanly.
    d.grow(l2, 1).unwrap();
    d.release(l2).unwrap();
    d.check_invariants().unwrap();

    // Verified P/D copy inherits exact source incarnation and rejects mismatched incarnation.
    let l3 = admit(&mut d, w, &a, 1, 2);
    assert_eq!(
        d.seal_verified_copy(l3, a[1], inc1 + 1, &[]),
        Err(Error::ChainMismatch)
    );
    assert_eq!(d.seal_verified_copy(l3, a[1], inc1, &[]), Ok(inc1));
    assert_eq!(d.lease(l3).unwrap().cur_incarnation(), inc1);
    assert_eq!(d.lease(l3).unwrap().depth(), 2);

    d.release(l3).unwrap();
    d.release(l1).unwrap();
    d.check_invariants().unwrap();
}

#[test]
fn evicted_and_rebuilt_page_invalidates_stale_child_incarnation() {
    let (mut d, w) = setup(false);
    let a = extend(&[], 55, 2);
    let l1 = admit(&mut d, w, &a, 0, 2);
    let p1 = d.seal_range(l1, 0, None, None, &[(a[0], &[][..])], true);
    let old_inc0 = p1.incarnation;
    assert_eq!(d.page_incarnation(a[0]), Some(old_inc0));
    d.release(l1).unwrap();

    // Evict a[0] completely from the workspace (last pool -> unregistered).
    let mut moves = Vec::new();
    let rec = d.reclaim(
        &Reclaim {
            pool: w,
            kind: KV,
            target_free: 64,
            max_nodes: 8,
        },
        &mut moves,
    );
    assert_eq!(rec.pages_removed, 1);
    assert!(d.page_incarnation(a[0]).is_none());
    assert!(d.evicted_head(a[0]));
    assert!(!d.evicted_head(PageKey(a[0].0 ^ (1 << 64))));

    // Rebuild a[0]: it gets a strictly newer incarnation.
    let l2 = admit(&mut d, w, &a, 0, 2);
    let p2 = d.seal_range(l2, 0, None, None, &[(a[0], &[][..])], true);
    let new_inc0 = p2.incarnation;
    assert!(new_inc0 > old_inc0);
    assert!(!d.evicted_head(a[0]));

    // Any stale child carrying the evicted parent's `old_inc0` is rejected!
    let stale = d.seal_range(l2, 1, Some(a[0]), Some(old_inc0), &[(a[1], &[][..])], true);
    assert_eq!(stale.depth, 1);
    assert_eq!(
        stale.rejected_at,
        Some((1, SealReject::PredecessorMismatch))
    );
    assert!(d.page_incarnation(a[1]).is_none());

    // Passing the current `new_inc0` succeeds and records `new_inc0` as parent incarnation.
    let fresh = d.seal_range(l2, 1, Some(a[0]), Some(new_inc0), &[(a[1], &[][..])], true);
    assert_eq!(fresh.depth, 2);
    assert_eq!(fresh.rejected_at, None);
    assert_eq!(d.page_parent_incarnation(a[1]), Some(new_inc0));

    d.release(l2).unwrap();
    d.check_invariants().unwrap();
}

#[test]
fn hot_workspace_readers_share_one_chain_and_yield_to_pressure() {
    let (mut d, p) = setup(true);
    let r = d.add_region(KV, 64).unwrap();
    let decode = d
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(r, 64)],
            next: Some(PoolId(0)),
        })
        .unwrap();
    let keys = extend(&[], 123, 4);
    let seed = admit(&mut d, decode, &keys, 0, 4);
    seal_all(&mut d, seed, &keys);
    d.release(seed).unwrap();

    let a = admit(&mut d, p, &keys, 4, 0);
    assert!(d.prefix_loading(p, &keys));
    assert_eq!(d.retain_hot_prefix(a).unwrap(), 0);
    let follower = admit(&mut d, p, &keys, 4, 0);
    assert!(d.lease(follower).unwrap().ticket().is_none());
    d.finish(d.lease(a).unwrap().ticket().unwrap(), true)
        .unwrap();
    assert!(!d.prefix_loading(p, &keys));
    let b = admit(&mut d, decode, &keys, 4, 0);
    d.finish(d.lease(b).unwrap().ticket().unwrap(), true)
        .unwrap();
    let primary = d.owner(keys[0], KV).unwrap();
    let head = d.lease(a).unwrap().table(KV).unwrap()[0];
    assert_eq!(d.retain_hot_prefix(a).unwrap(), 1);
    assert_eq!(d.retain_hot_prefix(follower).unwrap(), 0);
    d.release(a).unwrap();
    d.release(follower).unwrap();
    d.check_invariants().unwrap();
    assert_eq!(d.owner(keys[0], KV), Some(primary));
    assert_eq!(d.replicas(keys[1]).unwrap().count(), 1);
    let local = admit(&mut d, p, &keys, 1, 0);
    assert!(d.lease(local).unwrap().loads().is_empty());
    assert_eq!(d.lease(local).unwrap().table(KV).unwrap()[0], head);
    assert_eq!(reclaim_one(&mut d, p).freed, 0);
    d.release(local).unwrap();
    assert_eq!(reclaim_one(&mut d, p).freed, 1);
    assert_eq!(d.slot_state(head), Some(SlotState::Free));
    assert_eq!(d.owner(keys[0], KV), Some(primary));
    d.release(b).unwrap();
    d.check_invariants().unwrap();
}

#[test]
fn losing_a_primary_promotes_a_verified_hot_reader() {
    let (mut d, w) = setup(false);
    let keys = extend(&[], 17, 1);
    let seed = admit(&mut d, w, &keys, 0, 1);
    seal_all(&mut d, seed, &keys);
    d.release(seed).unwrap();
    let reader = admit(&mut d, w, &keys, 1, 0);
    let original = d.owner(keys[0], KV).unwrap();
    let region = d.add_region(KV, 8).unwrap();
    let pool = d
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(region, 8)],
            next: None,
        })
        .unwrap();
    let writer = admit(&mut d, pool, &keys, 1, 0);
    d.finish(d.lease(writer).unwrap().ticket().unwrap(), true)
        .unwrap();
    assert_eq!(d.retain_hot_prefix(reader).unwrap(), 1);
    d.release(reader).unwrap();
    d.release(writer).unwrap();
    d.fail_region(region);
    d.check_invariants().unwrap();
    assert_eq!(d.owner(keys[0], KV), Some(original));
    assert_eq!(d.replicas(keys[0]).unwrap().count(), 1);
}

#[test]
fn workspace_backup_rotation_keeps_readers_valid_and_does_not_resurrect_failed_fills() {
    let (mut d, w) = setup(false);
    let region = d.add_region(KV, 32).unwrap();
    let other = d
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(region, 32)],
            next: None,
        })
        .unwrap();
    let mut held = None;
    for id in 1..=3 {
        let keys = extend(&[], 1000 + id, 1);
        let seed = admit(&mut d, w, &keys, 0, 1);
        seal_all(&mut d, seed, &keys);
        d.release(seed).unwrap();
        let a = admit(&mut d, w, &keys, 1, 0);
        let b = admit(&mut d, other, &keys, 1, 0);
        let ticket = d.lease(b).unwrap().ticket().unwrap();
        d.finish(ticket, id != 3).unwrap();
        if id == 3 {
            assert_eq!(d.retain_hot_prefix(b).unwrap(), 0);
            assert_eq!(d.retain_hot_prefix(a).unwrap(), 0);
        } else {
            assert_eq!(d.retain_hot_prefix(a).unwrap(), 1);
        }
        if id == 1 {
            held = Some((a, d.lease(a).unwrap().table(KV).unwrap()[0]));
        } else {
            d.release(a).unwrap();
        }
        d.release(b).unwrap();
        d.check_invariants().unwrap();
    }
    let (a, slot) = held.unwrap();
    assert!(matches!(d.slot_state(slot), Some(SlotState::Holds { .. })));
    d.release(a).unwrap();
    assert_eq!(d.slot_state(slot), Some(SlotState::Free));
    assert_eq!(d.backups.len(), 1);
    d.check_invariants().unwrap();
}

mod eviction;

#[test]
fn unknown_pool_cannot_reclaim_or_report_capacity() {
    let (mut d, _) = setup(false);
    let pool = PoolId(u32::MAX);
    let req = Reclaim {
        pool,
        kind: KV,
        target_free: 1,
        max_nodes: 1,
    };
    assert_eq!(
        d.reclaim(&req, &mut Vec::new()).progress,
        ReclaimProgress::Impossible
    );
    assert_eq!(d.available(pool, KV), 0);
    assert_eq!(d.pool_stats(pool).quota, 0);
    assert_eq!(d.eviction_stats(pool), Default::default());
}

#[test]
fn retiring_a_shared_region_preserves_surviving_pool_offsets() {
    let mut d = Directory::new(&[Coverage::EveryPage]);
    let first = d.add_region(KV, 4).unwrap();
    let second = d.add_region(KV, 4).unwrap();
    let mut pool = || {
        d.add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(first, 2), (second, 2)],
            next: None,
        })
        .unwrap()
    };
    let a = pool();
    let b = pool();
    let keys = extend(&[], 31, 1);
    let id = admit(&mut d, a, &keys, 0, 1);
    d.seal(id, keys[0], &[]).unwrap();
    d.release(id).unwrap();
    d.fail_region(first);
    assert!(d.resident_path(first).is_empty());
    for pool in [a, b] {
        assert_eq!(d.pools[pool.0 as usize].quotas.len(), 1);
        assert_eq!(d.available(pool, KV), 2);
        let id = admit(&mut d, pool, &keys, 0, 1);
        assert_eq!(d.region_occupancy(second, pool), Some((1, 1)));
        d.release(id).unwrap();
    }
    d.check_invariants().unwrap();
}

#[test]
fn read_view_prefix_region_matches_inline_spill_and_epoch() {
    let mut d = Directory::new(&[Coverage::EveryPage]);
    let mut regions = Vec::new();
    let mut pools = Vec::new();
    for _ in 0..6 {
        let r = d.add_region(KV, 16).unwrap();
        let p = d
            .add_pool(&PoolSpec {
                class: PoolClass::Workspace,
                quotas: &[(r, 16)],
                next: None,
            })
            .unwrap();
        regions.push(r);
        pools.push(p);
    }

    let base = extend(&[], 41, 6);
    let fork = extend(&base[..3], 42, 3);
    let e0 = d.mutation_epoch();
    let l0 = admit(&mut d, pools[0], &base, 0, 6);
    seal_all(&mut d, l0, &base);
    let e1 = d.mutation_epoch();
    assert!(e1 > e0);

    // Split the segment at depth 3 by sealing a sibling branch in pool 0.
    let lf = admit(&mut d, pools[0], &fork, 3, 3);
    seal_all(&mut d, lf, &fork[3..]);
    let e2 = d.mutation_epoch();
    assert!(e2 > e1);

    // Replicate prefixes into pools 1..5 (5 additional copies, exercising both
    // the 4-copy inline array and spill chain).
    let mut leases = vec![l0, lf];
    for (idx, &p) in pools[1..].iter().enumerate() {
        let depth = (idx + 2) as u32;
        let l = admit(&mut d, p, &base[..depth as usize], depth, 0);
        let ticket = d.lease(l).unwrap().ticket().unwrap();
        d.finish(ticket, true).unwrap();
        leases.push(l);
    }
    let e3 = d.mutation_epoch();
    assert!(e3 > e2);
    d.check_invariants().unwrap();

    let view = d.read_view();
    let mut region_masks = vec![0u128; regions.len()];
    for (i, r) in regions.iter().enumerate() {
        region_masks[r.0 as usize] = 1u128 << i;
    }
    let mut starts: Vec<(usize, u128)> = (0..regions.len()).map(|i| (0, 1u128 << i)).collect();
    let mut out = vec![base.len() as u32; regions.len()];
    view.prefix_region_matches(
        &base,
        true,
        &region_masks,
        regions.len(),
        1,
        &mut starts,
        &mut out,
    );
    // Pool 0 has all 6; pools 1..5 have depths 2, 3, 4, 5, 6 respectively.
    assert_eq!(out, vec![6, 2, 3, 4, 5, 6]);

    // Compare the accelerated walk against independent per-key lookups.
    for keys in [
        &fork[..],
        &[base[0], base[0], base[2], fork[3]],
        &[base[0], base[3], PageKey(0)],
    ] {
        for chained in [false, true] {
            let mut out = vec![keys.len() as u32; regions.len()];
            let mut starts = vec![(2, 1 << 5), (1, 1 << 4), (1, 1 << 3), (0, 7)];
            view.prefix_region_matches(
                keys,
                chained,
                &region_masks,
                regions.len(),
                1,
                &mut starts,
                &mut out,
            );
            for (&region, n) in regions.iter().zip(out) {
                let expected = keys
                    .iter()
                    .take_while(|&&k| {
                        d.replicas(k)
                            .is_some_and(|mut copies| copies.any(|s| s.region() == region))
                    })
                    .count();
                assert_eq!(n as usize, expected);
            }
        }
    }
    #[cfg(feature = "serde")]
    {
        let now = std::time::Instant::now();
        let mut shadow = Directory::new(d.kinds());
        let base_image = d.migration_export(now).unwrap();
        let before = shadow.mutation_epoch();
        shadow.migration_import(&base_image, now).unwrap();
        assert!(shadow.mutation_epoch() > before);
        shadow.migration_start_delta().unwrap();
        let mut replay = Directory::new(d.kinds());
        replay.migration_import(&base_image, now).unwrap();
        shadow.check_invariants().unwrap();
        for &key in &base {
            assert!(shadow.replicas(key).unwrap().eq(d.replicas(key).unwrap()));
        }
        // Dropping two readers crosses the spill boundary.
        for &reader in &leases[1..3] {
            shadow.release(reader).unwrap();
        }
        let before = replay.mutation_epoch();
        replay
            .migration_apply_delta(&shadow.migration_delta(now).unwrap(), now)
            .unwrap();
        assert!(replay.mutation_epoch() > before);
        replay.check_invariants().unwrap();
        assert!(
            replay
                .replicas(base[0])
                .unwrap()
                .eq(shadow.replicas(base[0]).unwrap())
        );
        shadow.migration_stop_delta();
    }
    // Exclusion hides the page from every workspace.
    let slot = d
        .replicas(base[1])
        .unwrap()
        .find(|s| s.region() == regions[5])
        .unwrap();
    d.exclude_extent(regions[5], slot.index()..slot.index() + 1)
        .unwrap();
    let e4 = d.mutation_epoch();
    assert!(e4 > e3);

    let view = d.read_view();
    let mut starts: Vec<(usize, u128)> = (0..regions.len()).map(|i| (0, 1u128 << i)).collect();
    let mut out = vec![base.len() as u32; regions.len()];
    view.prefix_region_matches(
        &base,
        true,
        &region_masks,
        regions.len(),
        1,
        &mut starts,
        &mut out,
    );
    assert_eq!(out, vec![1; regions.len()]);

    for l in leases {
        d.release(l).unwrap();
    }
    let e5 = d.mutation_epoch();
    d.fail_region(regions[0]);
    assert!(d.mutation_epoch() > e5);
    d.check_invariants().unwrap();
}
