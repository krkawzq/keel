use super::*;
use crate::{Admit, Coverage, KindSet, PoolSpec, Reclaim, RegionId, SlotState};

const KV: KindId = KindId(0);

fn pool(dir: &mut Directory, class: PoolClass, quotas: &[(RegionId, u32)]) -> PoolId {
    dir.add_pool(&PoolSpec {
        class,
        quotas,
        next: None,
    })
    .unwrap()
}

fn entry(region: RegionId, index: u32, key: u128, prev: Option<u128>) -> Restored {
    Restored {
        span: None,
        slot: SlotId::new(region, index),
        key: PageKey(key),
        prev: prev.map(PageKey),
        kind: KV,
        pool: None,
        stamp: None,
    }
}

fn single(slots: u32) -> (Directory, RegionId, PoolId) {
    let mut d = Directory::new(&[Coverage::EveryPage]);
    let region = d.add_region(KV, slots).unwrap();
    let p = pool(&mut d, PoolClass::Persistent, &[(region, slots)]);
    (d, region, p)
}

#[test]
fn restore_respects_explicit_share_after_expanding_an_older_pool() {
    let mut d = Directory::new(&[Coverage::EveryPage]);
    let r = d.add_region(KV, 4).unwrap();
    let other = d.add_region(KV, 1).unwrap();
    let first = pool(&mut d, PoolClass::Persistent, &[(other, 1)]);
    let second = pool(&mut d, PoolClass::Persistent, &[(r, 2)]);
    d.add_pool_region(first, r, 2).unwrap();
    let entries = [
        Restored {
            pool: Some(second),
            ..entry(r, 1, 7, None)
        },
        Restored {
            pool: Some(first),
            ..entry(r, 2, 9, None)
        },
    ];
    assert_eq!(d.restore(&entries).unwrap().copies, 2);
    assert_eq!(d.pool_stats(first).used, 1);
    assert_eq!(d.pool_stats(second).used, 1);
    d.check_invariants().unwrap();
}

#[test]
fn missing_and_cyclic_prefixes_return_all_their_slots() {
    let (mut d, r, p) = single(16);
    let entries = [
        entry(r, 4, 3, Some(2)),
        entry(r, 12, 4, Some(2)),
        entry(r, 0, 2, Some(1)),
        entry(r, 1, 5, Some(5)),
        entry(r, 3, 6, Some(7)),
        entry(r, 6, 7, Some(6)),
        entry(r, 7, 8, Some(6)),
        entry(r, 8, 11, Some(10)),
        entry(r, 5, 10, None),
    ];
    assert_eq!(
        d.restore(&entries),
        Ok(RestoreReport {
            pages: 2,
            copies: 2,
            orphaned_pages: 7,
            orphaned_copies: 7,
            ..RestoreReport::default()
        })
    );
    assert_eq!(d.node_count(), 1);
    assert_eq!(d.pool_stats(p).used, 2);
    assert_eq!(
        d.pages()
            .map(|page| (page.key, page.prev, page.depth))
            .collect::<Vec<_>>(),
        [(PageKey(10), None, 1), (PageKey(11), Some(PageKey(10)), 2)]
    );
    for e in &entries[..7] {
        assert_eq!(d.slot_state(e.slot), Some(SlotState::Free));
    }
    d.check_invariants().unwrap();
    // The physical holes can be assigned again, including those past the
    // highest surviving slot, without handing out a restored replica.
    let mut allocated: Vec<_> = (0..14)
        .map(|_| d.take(p.0, r.0, super::super::Slot::Lease(0)))
        .collect();
    allocated.sort_unstable();
    assert_eq!(
        allocated,
        (0..16).filter(|i| *i != 5 && *i != 8).collect::<Vec<_>>()
    );
    for slot in allocated {
        d.release_slot(slot);
    }
    d.check_invariants().unwrap();
}

#[test]
fn rejects_invalid_reports_and_keeps_first_accepted_slot_and_predecessor() {
    let (mut d, r, p) = single(16);
    let wr = d.add_region(KV, 4).unwrap();
    let w = pool(&mut d, PoolClass::Workspace, &[(wr, 4)]);
    let failed = d.add_region(KV, 4).unwrap();
    d.fail_region(failed);
    let entries = [
        Restored {
            kind: KindId(1),
            ..entry(r, 0, 99, None)
        },
        entry(r, 0, 10, None),
        entry(r, 0, 99, None),
        entry(r, 2, 11, Some(10)),
        entry(r, 3, 11, None),
        entry(r, 4, 11, Some(10)),
        entry(r, 16, 88, None),
        entry(RegionId(123), 0, 88, None),
        entry(failed, 0, 88, None),
        Restored {
            pool: Some(w),
            ..entry(wr, 0, 88, None)
        },
        entry(wr, 1, 88, None),
        Restored {
            pool: Some(p),
            ..entry(wr, 2, 88, None)
        },
        Restored {
            pool: Some(PoolId(123)),
            ..entry(r, 5, 88, None)
        },
        entry(r, 6, 12, Some(88)),
        entry(r, 6, 13, None),
        entry(r, 7, 12, None),
    ];
    assert_eq!(
        d.restore(&entries),
        Ok(RestoreReport {
            pages: 2,
            copies: 2,
            rejected: 13,
            orphaned_pages: 1,
            orphaned_copies: 1,
        })
    );
    assert_eq!(
        d.replicas(PageKey(10)).unwrap().collect::<Vec<_>>(),
        [SlotId::new(r, 0)]
    );
    let mut copies: Vec<_> = d.replicas(PageKey(11)).unwrap().collect();
    copies.sort_unstable();
    assert_eq!(copies, [SlotId::new(r, 2)]);
    for i in [3, 4, 5, 6, 7] {
        assert_eq!(d.slot_state(SlotId::new(r, i)), Some(SlotState::Free));
    }
    assert_eq!(d.slot_state(SlotId::new(wr, 0)), Some(SlotState::Free));
    assert_eq!(d.slot_state(SlotId::new(failed, 0)), Some(SlotState::Dead));
    d.check_invariants().unwrap();
}

#[test]
fn quotas_reserve_in_report_order_and_default_to_lowest_pool() {
    let mut d = Directory::new(&[Coverage::EveryPage]);
    let r = d.add_region(KV, 10).unwrap();
    let w = pool(&mut d, PoolClass::Workspace, &[(r, 3)]);
    let p = pool(&mut d, PoolClass::Persistent, &[(r, 2)]);
    let q = pool(&mut d, PoolClass::Persistent, &[(r, 1)]);
    let entries = [
        Restored {
            pool: Some(w),
            ..entry(r, 0, 90, None)
        },
        entry(r, 1, 8, None),
        entry(r, 2, 9, Some(90)),
        Restored {
            pool: Some(p),
            ..entry(r, 3, 10, None)
        },
        entry(r, 4, 11, None),
        entry(r, 5, 12, None),
        Restored {
            pool: Some(q),
            ..entry(r, 6, 13, None)
        },
    ];
    assert_eq!(
        d.restore(&entries),
        Ok(RestoreReport {
            pages: 2,
            copies: 2,
            rejected: 4,
            orphaned_pages: 1,
            orphaned_copies: 1,
        })
    );
    for (i, key, pool) in [(1, 8, p), (4, 11, q)] {
        assert_eq!(
            d.slot_state(SlotId::new(r, i)),
            Some(SlotState::Holds {
                page: PageKey(key),
                pool,
                moving: false
            })
        );
    }
    assert_eq!(d.available(p, KV), 1);
    assert_eq!(d.available(q, KV), 0);
    assert_eq!(d.available(w, KV), 3);
    d.check_invariants().unwrap();
}

#[test]
fn every_page_kind_is_required_along_the_entire_prefix() {
    let mut d = Directory::new(&[Coverage::EveryPage, Coverage::EveryPage, Coverage::Boundary]);
    let index = KindId(1);
    let boundary = KindId(2);
    let r = d.add_region(KV, 16).unwrap();
    let s = d.add_region(index, 16).unwrap();
    let t = d.add_region(boundary, 4).unwrap();
    let p = pool(&mut d, PoolClass::Persistent, &[(r, 8), (s, 8), (t, 4)]);
    let q = pool(&mut d, PoolClass::Persistent, &[(r, 8), (s, 8)]);
    let entries = [
        entry(r, 0, 1, None),
        entry(r, 1, 2, Some(1)),
        Restored {
            kind: index,
            ..entry(s, 1, 2, Some(1))
        },
        entry(r, 2, 3, None),
        Restored {
            kind: index,
            pool: Some(q),
            ..entry(s, 2, 3, None)
        },
        Restored {
            kind: boundary,
            pool: Some(p),
            ..entry(t, 0, 3, None)
        },
        entry(r, 3, 4, Some(3)),
        Restored {
            kind: index,
            ..entry(s, 3, 4, Some(3))
        },
    ];
    assert_eq!(
        d.restore(&entries),
        Ok(RestoreReport {
            pages: 2,
            copies: 5,
            orphaned_pages: 2,
            orphaned_copies: 3,
            ..RestoreReport::default()
        })
    );
    assert_eq!(d.replicas(PageKey(3)).unwrap().len(), 3);
    let hit = d.query(&[PageKey(3), PageKey(4)], [boundary].into_iter().collect());
    assert_eq!((hit.deepest, hit.usable), (2, 1));
    assert_eq!(d.node_count(), 1);
    d.check_invariants().unwrap();
}

fn chain_keys(d: &Directory, pool: PoolId) -> Vec<PageKey> {
    let mut n = d.pools[pool.0 as usize].chain.head;
    let mut keys = Vec::new();
    while n != NONE {
        let member = &d.members[n as usize];
        keys.push(d.first_key(member.node));
        n = member.links.next;
    }
    keys
}

#[test]
fn timestamps_rank_segments_and_propagate_to_ancestors_in_each_pool() {
    let mut d = Directory::new(&[Coverage::EveryPage]);
    let r = d.add_region(KV, 32).unwrap();
    let p = pool(&mut d, PoolClass::Persistent, &[(r, 16)]);
    let q = pool(&mut d, PoolClass::Persistent, &[(r, 16)]);
    let entries: Vec<_> = [
        (32, Some(31), p, 80),
        (11, Some(10), p, 1),
        (2, None, p, 0),
        (20, Some(11), q, 0),
        (30, Some(20), p, 90),
        (31, Some(11), p, 5),
        (31, Some(11), q, 1000),
        (10, None, p, 0),
        (22, Some(20), q, 11),
        (1, None, p, 75),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, (key, prev, pool, stamp))| Restored {
        pool: Some(pool),
        stamp: Some(stamp),
        ..entry(r, i as u32, key, prev)
    })
    .collect();
    let report = d.restore(&entries).unwrap();
    assert_eq!((report.pages, report.copies, report.rejected), (9, 9, 1));
    assert_eq!(chain_keys(&d, p), [10, 30, 31, 1, 2].map(PageKey));
    assert_eq!(chain_keys(&d, q), [20, 22].map(PageKey));
    assert_eq!(d.pool_stats(p).parked, 0);
    assert_eq!(d.pool_stats(q).parked, 0);
    d.check_invariants().unwrap();
}

#[test]
fn missing_timestamps_order_by_depth_then_first_key() {
    let (mut d, r, p) = single(10);
    d.restore(&[
        entry(r, 0, 1, Some(8)),
        entry(r, 1, 7, None),
        entry(r, 2, 6, Some(8)),
        entry(r, 3, 8, None),
        entry(r, 4, 9, None),
    ])
    .unwrap();
    assert_eq!(chain_keys(&d, p), [7, 8, 9, 1, 6].map(PageKey));
    d.check_invariants().unwrap();
}

#[test]
fn restore_requires_quiescence_and_handles_previously_used_free_slots() {
    let (mut d, r, p) = single(16);
    let w = pool(&mut d, PoolClass::Workspace, &[(r, 0)]);
    let l = d
        .admit(&Admit {
            keys: &[],
            use_pages: 0,
            need: KindSet::new(),
            workspace: w,
            new_pages: 0,
            private: &[],
            accounted: 0,
        })
        .unwrap();
    assert_eq!(d.restore(&[]), Err(RestoreError::NotEmpty));
    assert!(d.lease(l).is_some());
    d.release(l).unwrap();

    let old = entry(r, 13, 1, None);
    let new = entry(r, 3, 2, None);
    assert_eq!(d.restore(&[old]).unwrap().pages, 1);
    assert_eq!(d.restore(&[new]), Err(RestoreError::NotEmpty));
    assert_eq!(
        d.reclaim(
            &Reclaim {
                pool: p,
                kind: KV,
                target_free: 16,
                max_nodes: 1
            },
            &mut Vec::new()
        )
        .pages_removed,
        1
    );
    assert_eq!(d.restore(&[new]).unwrap().pages, 1);
    assert_eq!(d.slot_state(old.slot), Some(SlotState::Free));
    assert_eq!(d.replicas(new.key).unwrap().collect::<Vec<_>>(), [new.slot]);
    d.check_invariants().unwrap();
}

#[test]
fn restore_rejects_a_pending_ticket_even_if_it_has_lost_all_slots() {
    let (mut d, r, p) = single(4);
    let wr = d.add_region(KV, 4).unwrap();
    let w = pool(&mut d, PoolClass::Workspace, &[(wr, 4)]);
    let restored = entry(r, 1, 1, None);
    assert_eq!(d.restore(&[restored]).unwrap().pages, 1);
    let lease = d
        .admit(&Admit {
            keys: &[restored.key],
            use_pages: 1,
            need: KindSet::new(),
            workspace: w,
            new_pages: 0,
            private: &[],
            accounted: 0,
        })
        .unwrap();
    let ticket = d.lease(lease).unwrap().ticket().unwrap();
    d.release(lease).unwrap();
    d.fail_region(wr);
    d.fail_region(r);
    assert_eq!(d.page_count(), 0);
    assert_eq!(d.pool_stats(w).used + d.pool_stats(p).used, 0);
    assert_eq!(d.restore(&[]), Err(RestoreError::NotEmpty));
    d.finish(ticket, false).unwrap();
    assert_eq!(d.restore(&[]), Ok(RestoreReport::default()));
    d.check_invariants().unwrap();
}

#[test]
fn restored_idle_time_starts_at_import_independently_of_rank() {
    let (mut dir, region, src) = single(1);
    let dst = dir.add_region(KV, 1).unwrap();
    let dst = pool(&mut dir, PoolClass::Persistent, &[(dst, 1)]);
    dir.set_pool_next(src, Some(dst)).unwrap();
    dir.test_tick = Some(0);
    dir.set_eviction_policy(Some(Box::new(
        crate::IdleExpiration::new(std::time::Duration::from_nanos(10)).unwrap(),
    )));
    dir.test_tick = Some(100);
    let mut item = entry(region, 0, 1, None);
    item.stamp = Some(u64::MAX);
    dir.restore(&[item]).unwrap();
    dir.test_tick = Some(109);
    assert_eq!(dir.sync_reclaim(src.0, KV, 1), 0);
    dir.test_tick = Some(110);
    let mut moves = Vec::new();
    let out = dir.reclaim(
        &Reclaim {
            pool: src,
            kind: KV,
            target_free: 1,
            max_nodes: 1,
        },
        &mut moves,
    );
    assert_eq!(out.pages_removed, 1);
    assert!(moves.is_empty());
    dir.check_invariants().unwrap();
}
