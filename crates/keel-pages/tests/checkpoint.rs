//! Request checkpoints share the physical directory with immutable page chains.
use keel_pages::catalog::{CheckpointKey, Lifecycle, ReqNodeId, RequestTree};
use keel_pages::{
    Admit, Coverage, Directory, Error, KindId, KindSet, LeaseId, PageKey, PoolClass, PoolId,
    PoolSpec, Reclaim, RegionId, SlotState, SnapshotError,
};

const KV: KindId = KindId(0);
const INDEX: KindId = KindId(1);
const STATE: KindId = KindId(2);
const KEYS: [PageKey; 3] = [PageKey(1), PageKey(2), PageKey(3)];

fn setup(state_capacity: u32) -> (Directory, PoolId, [RegionId; 3]) {
    let mut dir = Directory::new(&[Coverage::EveryPage, Coverage::EveryPage, Coverage::Request]);
    let ids = [
        dir.add_region(KV, 16).unwrap(),
        dir.add_region(INDEX, 16).unwrap(),
        dir.add_region(STATE, state_capacity).unwrap(),
    ];
    let w = dir
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(ids[0], 16), (ids[1], 16), (ids[2], state_capacity)],
            next: None,
        })
        .unwrap();
    (dir, w, ids)
}

fn admit(pool: PoolId, keys: &[PageKey], new_pages: u32) -> Admit<'_> {
    Admit {
        keys,
        use_pages: keys.len() as u32,
        workspace: pool,
        need: KindSet::new(),
        new_pages,
        private: &[(STATE, 1)],
        accounted: 0,
    }
}

fn at(tail: &[u32]) -> CheckpointKey {
    CheckpointKey::new(
        17,
        11,
        384 + tail.len() as u64,
        KEYS.last().copied(),
        tail,
        None,
    )
}

fn freeze(
    dir: &mut Directory,
    lease: LeaseId,
    key: CheckpointKey,
    parent: Option<ReqNodeId>,
) -> ReqNodeId {
    let state = dir.lease(lease).unwrap().private()[0];
    let id = dir
        .checkpoint(lease, key, &KEYS, &[state], false, parent)
        .unwrap();
    dir.check_invariants().unwrap();
    dir.release(lease).unwrap();
    dir.check_invariants().unwrap();
    id
}

fn first(dir: &mut Directory, pool: PoolId, key: CheckpointKey) -> ReqNodeId {
    let lease = dir.admit(&admit(pool, &[], 4)).unwrap();
    for k in KEYS {
        dir.seal(lease, k, &[]).unwrap();
    }
    freeze(dir, lease, key, None)
}

#[test]
fn request_pressure_only_reclaims_idle_state_and_reports_remaining_work() {
    let (mut d, w, _) = setup(2);
    let a = first(&mut d, w, at(&[1]));
    let next = d.admit(&admit(w, &KEYS, 1)).unwrap();
    freeze(&mut d, next, at(&[2]), None);
    let req = Reclaim {
        pool: w,
        kind: STATE,
        target_free: 2,
        max_nodes: 1,
    };
    let mut moves = Vec::new();
    let step = d.reclaim(&req, &mut moves);
    assert_eq!(step.progress, keel_pages::ReclaimProgress::Yield);
    assert!(d.requests().get(a).is_none());
    assert_eq!(
        d.reclaim(&req, &mut moves).progress,
        keel_pages::ReclaimProgress::Ready
    );
    let active = d
        .admit(&Admit {
            private: &[(STATE, 2)],
            ..admit(w, &[], 0)
        })
        .unwrap();
    assert!(matches!(
        d.admit(&admit(w, &[], 0)),
        Err(Error::Exhausted { kind: STATE, .. })
    ));
    assert_eq!(d.page_count(), 3);
    assert_eq!(
        d.reclaim(&req, &mut moves).progress,
        keel_pages::ReclaimProgress::NoCandidate
    );
    assert!(moves.is_empty());
    assert_eq!(d.page_count(), 3);
    d.release(active).unwrap();
    d.check_invariants().unwrap();
}

#[test]
fn exact_position_branches_share_full_pages_and_copy_private_tails() {
    let (mut d, w, _) = setup(3);
    let original = at(&[10, 11, 12, 13, 14, 15]);
    let id = first(&mut d, w, original);
    let (r1, a) = d.read_checkpoint(id, original).unwrap();
    let (r2, b) = d.read_checkpoint(id, original).unwrap();
    assert_eq!(a, b);
    assert_eq!(a.tail.len(), 2);
    assert_eq!(a.key.position, 390);
    assert_eq!(d.trim_checkpoints(w, 0), 0);
    assert!(matches!(d.snapshot(|_| true), Err(SnapshotError::Busy)));
    let child1 = d.admit(&admit(w, &KEYS, 1)).unwrap();
    let child2 = d.admit(&admit(w, &KEYS, 1)).unwrap();
    for (kind, slot) in a.tail {
        let ua = d.lease(child1).unwrap().table(kind).unwrap();
        let ub = d.lease(child2).unwrap().table(kind).unwrap();
        assert_eq!(ua[..3], ub[..3]);
        assert_ne!(ua[3], ub[3]);
        assert_ne!(ua[3], slot);
        assert_ne!(ub[3], slot);
    }
    assert!(matches!(
        d.admit(&admit(w, &KEYS, 1)),
        Err(Error::Exhausted { kind: STATE, .. })
    ));
    d.check_invariants().unwrap();
    d.finish_checkpoint_read(r2).unwrap();
    assert_eq!(d.finish_checkpoint_read(r2), Err(Error::UnknownTicket));
    d.finish_checkpoint_read(r1).unwrap();
    let ka = at(&[10, 11, 12, 13, 14, 15, 16]);
    let kb = at(&[10, 11, 12, 13, 14, 15, 17]);
    let ia = freeze(&mut d, child1, ka, Some(id));
    let ib = freeze(&mut d, child2, kb, Some(id));
    assert_eq!(d.requests().get(id).unwrap().children(), [ia, ib]);
    assert_eq!(
        d.checkpoint_positions(17, 11, 391).collect::<Vec<_>>(),
        [391, 390]
    );
    assert_eq!(
        d.checkpoint_positions(17, 11, 390).collect::<Vec<_>>(),
        [390]
    );
    let idle = d.admit(&admit(w, &[], 0)).unwrap();
    assert_eq!(d.find_checkpoint(original), None);
    assert_eq!(d.requests().get(id).unwrap().lifecycle(), Lifecycle::Branch);
    d.check_invariants().unwrap();
    d.release(idle).unwrap();
    assert_eq!(d.trim_checkpoints(w, 1), 1);
    assert!(d.requests().get(id).is_none());
    assert_eq!(d.requests().get(ib).unwrap().parent(), None);
    assert_eq!(d.clear_checkpoints(), 1);
    assert!(d.requests().is_empty());
    assert_eq!(d.page_count(), 3);
    assert_eq!(d.available(w, STATE), 3);
    d.check_invariants().unwrap();
}

#[test]
fn exclusive_inheritance_is_atomic_and_rejects_old_ids() {
    let (mut d, w, _) = setup(1);
    let key = at(&[90]);
    let old = first(&mut d, w, key);
    let (r, view) = d.read_checkpoint(old, key).unwrap();
    let dest = d
        .admit(&Admit {
            private: &[],
            ..admit(w, &KEYS, 0)
        })
        .unwrap();
    assert_eq!(d.steal_checkpoint(old, key, dest), Err(Error::NotPrivate));
    d.finish_checkpoint_read(r).unwrap();
    assert_eq!(d.steal_checkpoint(old, key, dest).unwrap(), view);
    assert_eq!(d.find_checkpoint(key), None);
    let lease = d.lease(dest).unwrap();
    for &(kind, slot) in &view.tail {
        assert_eq!(lease.table(kind).unwrap()[3], slot);
    }
    assert_eq!(lease.private(), [view.states[0].1]);
    d.check_invariants().unwrap();
    let new = freeze(&mut d, dest, key, None);
    assert_ne!(old, new);
    assert_eq!(d.read_checkpoint(old, key), Err(Error::NotCached));
    assert_eq!(d.find_checkpoint(key), Some(new));
    d.check_invariants().unwrap();
}

#[test]
fn rejecting_incomplete_or_unrelated_groups_preserves_source_ownership() {
    let (mut d, w, _) = setup(3);
    let key = at(&[]);
    let orig = first(&mut d, w, key);
    let lease = d.admit(&admit(w, &KEYS, 0)).unwrap();
    let other = d.admit(&admit(w, &KEYS, 0)).unwrap();
    let state = d.lease(lease).unwrap().private()[0];
    let foreign = d.lease(other).unwrap().private()[0];
    for bad in [&[][..], &[foreign], &[state, state]] {
        assert_eq!(
            d.checkpoint(lease, key, &KEYS, bad, false, None),
            Err(Error::NotPrivate)
        );
    }
    assert_eq!(
        d.checkpoint(lease, at(&[8]), &KEYS, &[state], false, None),
        Err(Error::NoEntry)
    );
    assert_eq!(
        d.checkpoint(lease, key, &KEYS[..2], &[state], false, None),
        Err(Error::ChainMismatch)
    );
    assert_eq!(
        d.checkpoint(lease, key, &KEYS, &[state], false, None),
        Ok(orig)
    );
    assert_eq!(d.lease(lease).unwrap().private(), &[state]);
    d.release(other).unwrap();
    d.release(lease).unwrap();
    for bad in [
        CheckpointKey { scope: 18, ..key },
        CheckpointKey { format: 12, ..key },
        CheckpointKey {
            position: 383,
            ..key
        },
        CheckpointKey {
            prefix: Some(PageKey(99)),
            ..key
        },
        at(&[11]),
    ] {
        assert_eq!(d.find_checkpoint(bad), None);
        assert_eq!(d.read_checkpoint(orig, bad), Err(Error::NotCached));
    }
    let with_media = CheckpointKey::new(17, 11, 385, key.prefix, &[11], Some(&[4; 16]));
    assert_ne!(with_media, at(&[11]));
    assert_ne!(
        with_media,
        CheckpointKey::new(17, 11, 385, key.prefix, &[11], Some(&[5; 16]))
    );
    d.check_invariants().unwrap();
}

#[test]
fn failed_anchor_invalidates_only_dependent_groups_and_fences_surviving_slots() {
    let (mut d, w, regions) = setup(2);
    let key = at(&[8]);
    let id = first(&mut d, w, key);
    let lease = d.admit(&admit(w, &[], 0)).unwrap();
    let independent = CheckpointKey { format: 20, ..key };
    let own = d.lease(lease).unwrap().private()[0];
    let root = d
        .checkpoint(lease, independent, &KEYS, &[own], true, None)
        .unwrap();
    d.release(lease).unwrap();
    let (r1, data) = d.read_checkpoint(id, key).unwrap();
    let (r2, _) = d.read_checkpoint(id, key).unwrap();
    let tail = data.tail.iter().find(|(k, _)| *k == INDEX).unwrap().1;
    let state = data.states[0].1;
    assert_eq!(d.fail_region(regions[0]).pages_removed, 3);
    assert_eq!(d.find_checkpoint(key), None);
    assert_eq!(d.find_checkpoint(independent), Some(root));
    d.check_invariants().unwrap();
    assert_eq!(d.finish_checkpoint_read(r1), Err(Error::Broken));
    assert_eq!(d.available(w, STATE), 0);
    assert_eq!(d.available(w, INDEX), 15);
    d.check_invariants().unwrap();
    assert_eq!(d.finish_checkpoint_read(r2), Err(Error::Broken));
    assert_eq!(d.slot_state(tail), Some(SlotState::Free));
    assert_eq!(d.slot_state(state), Some(SlotState::Free));
    let (read, view) = d.read_checkpoint(root, independent).unwrap();
    assert!(view.tail.is_empty());
    d.finish_checkpoint_read(read).unwrap();
    d.check_invariants().unwrap();
}

#[test]
fn prefix_pin_survives_split_and_reclaim_then_invalidates_on_unregistration() {
    let (mut d, w, _) = setup(2);
    let key = at(&[]);
    let id = first(&mut d, w, key);
    let (read, _) = d.read_checkpoint(id, key).unwrap();
    let other = d.admit(&admit(w, &KEYS[..1], 1)).unwrap();
    d.seal(other, PageKey(15), &[]).unwrap();
    d.release(other).unwrap();
    let reclaim = Reclaim {
        pool: w,
        kind: KV,
        target_free: 16,
        max_nodes: 16,
    };
    d.reclaim(&reclaim, &mut Vec::new());
    assert_eq!(d.page_count(), 3);
    assert_eq!(d.find_checkpoint(key), Some(id));
    d.check_invariants().unwrap();
    d.finish_checkpoint_read(read).unwrap();
    d.reclaim(&reclaim, &mut Vec::new());
    assert_eq!(d.page_count(), 0);
    assert_eq!(d.find_checkpoint(key), None);
    assert_eq!(d.available(w, STATE), 2);
    d.check_invariants().unwrap();
}

#[test]
fn generational_forks_collapse_expired_ancestry_under_rolling_pressure() {
    let mut tree = RequestTree::default();
    let mut active = tree.spawn(None, at(&[])).unwrap();
    let old = active;
    for position in 385..2048 {
        let key = CheckpointKey {
            position,
            ..at(&[])
        };
        tree.advance(active, key).unwrap();
        assert_eq!(tree.advance(active, at(&[])), Err(Error::ChainMismatch));
        tree.checkpoint(active).unwrap();
        assert!(tree.advance(active, key).is_err());
        assert!(
            tree.spawn(Some(active), CheckpointKey { scope: 22, ..key })
                .is_err()
        );
        let a = tree.spawn(Some(active), key).unwrap();
        let b = tree.spawn(Some(active), key).unwrap();
        tree.prune(active).unwrap();
        tree.check_invariants().unwrap();
        tree.prune(a).unwrap();
        active = b;
        assert_eq!(tree.len(), 1);
        assert!(tree.get(old).is_none());
        tree.check_invariants().unwrap();
    }
    tree.prune(active).unwrap();
    assert!(tree.is_empty());
}

#[test]
fn state_only_workspace_enforces_scope_limits_and_lru_under_pinned_reads() {
    let mut d = Directory::new(&[Coverage::Request]);
    let state = d.add_region(KV, 3).unwrap();
    let w = d
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(state, 3)],
            next: None,
        })
        .unwrap();
    let mut rows = Vec::new();
    for i in 0..3 {
        let lease = d
            .admit(&Admit {
                private: &[(KV, 1)],
                ..admit(w, &[], 0)
            })
            .unwrap();
        let key = CheckpointKey::new(i % 2, 1, 1, None, &[i as u32], None);
        let slot = d.lease(lease).unwrap().private()[0];
        let id = d.checkpoint(lease, key, &[], &[slot], true, None).unwrap();
        d.release(lease).unwrap();
        rows.push((id, key));
    }
    let (read, _) = d.read_checkpoint(rows[0].0, rows[0].1).unwrap();
    assert_eq!(d.trim_checkpoint_scope(w, Some(0), 1), 1);
    assert_eq!(d.find_checkpoint(rows[2].1), None);
    d.finish_checkpoint_read(read).unwrap();
    let reclaimed = d.reclaim(
        &Reclaim {
            pool: w,
            kind: KV,
            target_free: 3,
            max_nodes: 1,
        },
        &mut Vec::new(),
    );
    assert_eq!(reclaimed.freed, 1);
    assert_eq!(d.find_checkpoint(rows[1].1), None);
    assert_eq!(d.find_checkpoint(rows[0].1), Some(rows[0].0));
    d.check_invariants().unwrap();
}

#[test]
fn reversible_pause_retains_checkpoint_after_last_reader() {
    let (mut d, w, regions) = setup(2);
    let key = at(&[99]);
    let id = first(&mut d, w, key);
    let (read, _) = d.read_checkpoint(id, key).unwrap();
    d.set_region_read_only(regions[2]).unwrap();
    assert_eq!(d.find_checkpoint(key), None);
    d.finish_checkpoint_read(read).unwrap();
    d.check_invariants().unwrap();
    d.set_region_draining(regions[2], false).unwrap();
    assert_eq!(d.find_checkpoint(key), Some(id));
    d.check_invariants().unwrap();
}

#[test]
fn draining_waits_for_active_readers_and_avoids_new_reservations() {
    let (mut d, w, regions) = setup(2);
    let key = at(&[99]);
    let id = first(&mut d, w, key);
    let (read, item) = d.read_checkpoint(id, key).unwrap();
    d.set_region_draining(regions[2], true).unwrap();
    assert_eq!(d.find_checkpoint(key), None);
    assert_eq!(d.read_checkpoint(id, key), Err(Error::NotCached));
    assert_ne!(d.slot_state(item.states[0].1), Some(SlotState::Free));
    d.check_invariants().unwrap();
    d.finish_checkpoint_read(read).unwrap();
    assert_eq!(d.slot_state(item.states[0].1), Some(SlotState::Free));
    assert!(d.requests().is_empty());
    d.check_invariants().unwrap();
}

#[test]
fn failed_state_region_keeps_the_surviving_tail_until_last_reader() {
    let (mut d, w, regions) = setup(2);
    let key = at(&[42]);
    let id = first(&mut d, w, key);
    let (read, item) = d.read_checkpoint(id, key).unwrap();
    let tail = item.tail[0].1;
    d.fail_region(regions[2]);
    d.add_region_recycling(STATE, 2).unwrap();
    assert_eq!(d.slot_state(item.states[0].1), Some(SlotState::Dead));
    assert_eq!(d.find_checkpoint(key), None);
    assert!(d.region_in_use(tail.region()));
    assert_ne!(d.slot_state(tail), Some(SlotState::Free));
    assert_eq!(d.page_count(), 3);
    d.check_invariants().unwrap();
    assert_eq!(d.finish_checkpoint_read(read), Err(Error::Broken));
    d.add_region_recycling(STATE, 2).unwrap();
    assert_eq!(d.slot_state(item.states[0].1), None);
    assert!(!d.region_in_use(tail.region()));
    assert_eq!(d.slot_state(tail), Some(SlotState::Free));
    assert!(d.requests().is_empty());
    d.check_invariants().unwrap();
}

#[test]
fn interleaved_reader_fences_reclaim_and_republication_match_an_lru_model() {
    use std::collections::{HashMap, VecDeque};

    let mut dir = Directory::new(&[Coverage::Request]);
    let state = dir.add_region(KV, 8).unwrap();
    let pool = dir
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(state, 8)],
            next: None,
        })
        .unwrap();
    let mut idle = VecDeque::new();
    let mut owners = HashMap::new();
    let mut reads = Vec::new();
    let mut rng = 581_u64;
    for step in 0..4096 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        let token = (rng >> 32) as u32 % 16;
        let key = CheckpointKey::new(11, 12, 1, None, &[token], None);
        match (rng >> 20) % 5 {
            0 | 1 if !owners.contains_key(&key) => {
                let result = dir.admit(&Admit {
                    private: &[(KV, 1)],
                    ..admit(pool, &[], 0)
                });
                if owners.len() == 8 {
                    if let Some(old) = idle.pop_front() {
                        owners.remove(&old);
                    } else {
                        assert!(matches!(result, Err(Error::Exhausted { .. })));
                        dir.check_invariants().unwrap();
                        continue;
                    }
                }
                let lease = result.unwrap();
                let slot = dir.lease(lease).unwrap().private()[0];
                let id = dir
                    .checkpoint(lease, key, &[], &[slot], true, None)
                    .unwrap();
                dir.release(lease).unwrap();
                owners.insert(key, (id, 0usize));
                idle.push_back(key);
            }
            2 if owners.contains_key(&key) => {
                let (id, n) = owners.get_mut(&key).unwrap();
                let (r, _) = dir.read_checkpoint(*id, key).unwrap();
                idle.retain(|item| *item != key);
                *n += 1;
                reads.push((r, key));
            }
            3 if !reads.is_empty() => {
                let (r, other) = reads.swap_remove((rng as usize) % reads.len());
                dir.finish_checkpoint_read(r).unwrap();
                let (_, n) = owners.get_mut(&other).unwrap();
                *n -= 1;
                if *n == 0 {
                    idle.push_back(other);
                }
            }
            4 => {
                let keep = (rng as usize) % 9;
                let evict = (owners.len().saturating_sub(keep)).min(idle.len());
                assert_eq!(dir.trim_checkpoints(pool, keep), evict);
                for old in idle.drain(..evict) {
                    owners.remove(&old);
                }
            }
            _ => {}
        }
        assert_eq!(dir.checkpoint_count(pool), owners.len(), "step {step}");
        assert_eq!(dir.pool_stats(pool).nodes as usize, idle.len());
        assert_eq!(dir.available(pool, KV) as usize, 8 - owners.len());
        for (&key, &(id, _)) in &owners {
            assert_eq!(dir.find_checkpoint(key), Some(id));
        }
        dir.check_invariants().unwrap();
    }
    for (read, _) in reads {
        dir.finish_checkpoint_read(read).unwrap();
    }
    dir.clear_checkpoints();
    dir.check_invariants().unwrap();
    assert_eq!(dir.available(pool, KV), 8);
}

#[test]
fn wrong_directory_cannot_retire_an_active_checkpoint_read() {
    let (mut a, wa, _) = setup(1);
    let (mut b, wb, _) = setup(1);
    let key = at(&[99]);
    let ca = first(&mut a, wa, key);
    let cb = first(&mut b, wb, key);
    let ra = a.read_checkpoint(ca, key).unwrap().0;
    let rb = b.read_checkpoint(cb, key).unwrap().0;
    assert_eq!(a.finish_checkpoint_read(rb), Err(Error::UnknownTicket));
    assert_eq!(b.finish_checkpoint_read(ra), Err(Error::UnknownTicket));
    assert_eq!(a.clear_checkpoints(), 0);
    assert_eq!(b.clear_checkpoints(), 0);
    a.finish_checkpoint_read(ra).unwrap();
    b.finish_checkpoint_read(rb).unwrap();
    assert_eq!(a.clear_checkpoints(), 1);
    assert_eq!(b.clear_checkpoints(), 1);
}

#[cfg(feature = "serde")]
#[test]
fn migration_preserves_catalog_order_and_outstanding_checkpoint_read() {
    let (mut d, w, _) = setup(2);
    let key = at(&[1]);
    let id = first(&mut d, w, key);
    let (read, view) = d.read_checkpoint(id, key).unwrap();
    let next = d.admit(&admit(w, &KEYS, 1)).unwrap();
    freeze(&mut d, next, at(&[2]), None);
    let now = std::time::Instant::now();
    let mut target = Directory::new(&[Coverage::EveryPage, Coverage::EveryPage, Coverage::Request]);
    let bytes = d.migration_export(now).unwrap();
    target.migration_import(&bytes, now).unwrap();
    assert_eq!(target.migration_export(now).unwrap(), bytes);
    let (another, same) = target.read_checkpoint(id, key).unwrap();
    assert_eq!(view, same);
    assert_ne!(another, read);
    assert_eq!(target.trim_checkpoints(w, 0), 1);
    target.finish_checkpoint_read(read).unwrap();
    assert_eq!(
        target.finish_checkpoint_read(read),
        Err(Error::UnknownTicket)
    );
    target.finish_checkpoint_read(another).unwrap();
    assert_eq!(target.trim_checkpoints(w, 0), 1);
    target.check_invariants().unwrap();
}
