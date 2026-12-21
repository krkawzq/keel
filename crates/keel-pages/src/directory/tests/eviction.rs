use super::*;
use crate::{EvictionAction, EvictionCandidate, EvictionPolicy, IdleExpiration};
use std::time::Duration;

fn limit(d: &mut Directory, ticks: u64) {
    d.set_eviction_policy(
        IdleExpiration::new(Duration::from_nanos(ticks))
            .map(|rule| Box::new(rule) as Box<dyn EvictionPolicy>),
    );
}

fn request(pool: PoolId) -> Reclaim {
    Reclaim {
        pool,
        kind: KV,
        target_free: 64,
        max_nodes: 1,
    }
}

fn publish(d: &mut Directory, w: PoolId, keys: &[PageKey]) {
    let lease = admit(d, w, keys, 0, keys.len() as u32);
    seal_all(d, lease, keys);
    d.release(lease).unwrap();
}

fn tier(d: &mut Directory, class: PoolClass, slots: u32, next: Option<PoolId>) -> PoolId {
    let r = d.add_region(KV, slots).unwrap();
    d.add_pool(&PoolSpec {
        class,
        quotas: &[(r, slots)],
        next,
    })
    .unwrap()
}

fn transfer(d: &mut Directory, key: PageKey, kind: KindId, dst_pool: PoolId) -> Move {
    let src = d.owner(key, kind).unwrap();
    let mut moves = Vec::new();
    let step = d
        .evacuate_region(
            &Evacuate {
                region: src.region(),
                dst_pool,
                cursor: src.index(),
                max_scan: 1,
                max_moves: 1,
                require_persistent_backup: true,
            },
            &mut moves,
        )
        .unwrap();
    assert_eq!((step.moves, moves[0].src), (1, src));
    d.check_invariants().unwrap();
    moves[0]
}

struct FullChain {
    d: Directory,
    gpu: PoolId,
    local: PoolId,
    shared: PoolId,
    a: Vec<PageKey>,
    b: Vec<PageKey>,
    other: Vec<PageKey>,
}

fn full_chain() -> FullChain {
    let mut d = Directory::new(&[Coverage::EveryPage]);
    let shared = tier(&mut d, PoolClass::Persistent, 1, None);
    let local = tier(&mut d, PoolClass::Persistent, 1, Some(shared));
    let gpu = tier(&mut d, PoolClass::Workspace, 4, Some(local));
    let (a, b) = fork(&mut d, gpu);
    // The shared two-page parent spans both host tiers. Both suffixes stay on GPU.
    for (key, pool) in [(a[0], shared), (a[1], local)] {
        let mv = transfer(&mut d, key, KV, pool);
        d.finish(mv.ticket, true).unwrap();
    }
    let other = extend(&[], 30, 2);
    publish(&mut d, gpu, &other);
    for p in [shared, local, gpu] {
        assert_eq!(d.available(p, KV), 0);
        assert_eq!(d.sync_reclaim(p.0, KV, 1), 0);
        assert_eq!(d.available(p, KV), 0);
        d.check_invariants().unwrap();
    }
    assert_eq!(d.pool_stats(shared).parked, 1);
    assert_eq!(d.pool_stats(local).parked, 1);
    assert_eq!(d.pool_stats(gpu).parked, 3);
    FullChain {
        d,
        gpu,
        local,
        shared,
        a,
        b,
        other,
    }
}

fn pressure(d: &mut Directory, pool: PoolId, target_free: u32) -> Reclaimed {
    let mut moves = Vec::new();
    let out = d.reclaim(
        &Reclaim {
            pool,
            kind: KV,
            target_free,
            max_nodes: 8,
        },
        &mut moves,
    );
    assert!(out.nodes <= 8 && out.downstream_nodes <= 1024);
    assert!(moves.is_empty());
    assert_eq!((out.tickets, out.moves), (0, 0));
    d.check_invariants().unwrap();
    out
}

#[test]
fn reclaim_full_chain_with_parked_ancestors_makes_progress() {
    let FullChain {
        mut d,
        gpu,
        local,
        shared,
        a,
        b,
        ..
    } = full_chain();
    let out = pressure(&mut d, gpu, 1);
    assert_eq!(out.progress, ReclaimProgress::Ready);
    assert_eq!(out.downstream_nodes, 2);
    assert_eq!(
        (
            out.nodes,
            out.freed,
            out.pages_removed,
            out.pressure_pages_removed
        ),
        (1, 1, 1, 1)
    );
    assert_eq!(
        (out.blocked, out.blocked_kind, out.blocked_bytes),
        (None, None, None)
    );
    assert_eq!(d.query(&a, KindSet::new()).deepest, 2);
    assert_eq!(d.query(&b, KindSet::new()).deepest, 3);
    assert_eq!(d.pool_stats(shared).parked, 0);
    let out = pressure(&mut d, shared, 1);
    assert_eq!((out.freed, out.pages_removed), (1, 3));
    assert_eq!((d.available(local, KV), d.available(gpu, KV)), (1, 2));

    let FullChain {
        mut d,
        gpu,
        local,
        shared,
        a,
        b,
        other,
    } = full_chain();
    let lease = admit(&mut d, gpu, &other, 2, 0);
    let (pin, _) = d.pin_page_for_fork(a[2], 0).unwrap();
    let sink = tier(&mut d, PoolClass::Persistent, 1, None);
    let mv = transfer(&mut d, b[2], KV, sink);
    let out = pressure(&mut d, gpu, 2);
    assert_eq!(
        (out.progress, out.freed, out.pages_removed),
        (ReclaimProgress::Pending, 0, 0)
    );
    assert_eq!(d.page_count(), 6);
    d.unpin_prefix(pin).unwrap();
    // Pruning the idle sibling merges the parent into the moving leaf.
    let out = pressure(&mut d, gpu, 2);
    assert_eq!((out.freed, out.pressure_pages_removed), (1, 1));
    assert_eq!(d.owner(a[2], KV), None);
    for p in [shared, local] {
        let out = pressure(&mut d, p, 1);
        assert_eq!((out.freed, out.pages_removed), (0, 0));
    }
    assert_eq!(
        d.slot_state(mv.src),
        Some(SlotState::Holds {
            page: b[2],
            pool: gpu,
            moving: true
        })
    );
    assert_eq!(
        d.slot_state(mv.dst),
        Some(SlotState::Writing { pool: sink })
    );
    d.finish(mv.ticket, false).unwrap();
    assert_eq!(d.slot_state(mv.dst), Some(SlotState::Free));
    assert_eq!(pressure(&mut d, shared, 1).pages_removed, 3);
    assert_eq!(d.slot_state(mv.src), Some(SlotState::Free));
    assert_eq!(d.available(gpu, KV), 2);
    d.release(lease).unwrap();
    d.check_invariants().unwrap();
}

#[test]
fn reclaim_all_leaves_pinned_or_leased_returns_bounded_backpressure() {
    let FullChain {
        mut d,
        gpu,
        local,
        shared,
        a,
        b,
        other,
    } = full_chain();
    let pa = d.pin_prefix(&a, 3).unwrap();
    let pb = d.pin_prefix(&b, 3).unwrap();
    let lease = admit(&mut d, gpu, &other, 2, 0);
    for pool in [gpu, local, shared] {
        let out = pressure(&mut d, pool, 1);
        assert_eq!(out.progress, ReclaimProgress::NoCandidate);
        assert_eq!(
            (
                out.nodes,
                out.downstream_nodes,
                out.freed,
                out.pages_removed
            ),
            (0, 0, 0, 0)
        );
        assert_eq!(d.available(pool, KV), 0);
    }
    assert_eq!(d.page_count(), 6);
    d.unpin_prefix(pa).unwrap();
    assert_eq!(pressure(&mut d, gpu, 1).freed, 1);
    assert_eq!(d.query(&b, KindSet::new()).deepest, 3);
    d.unpin_prefix(pb).unwrap();
    d.release(lease).unwrap();
    d.check_invariants().unwrap();
}

#[test]
fn local_reclaim_waits_for_a_moving_gpu_component_of_the_same_leaf() {
    let mut d = Directory::new(&[Coverage::EveryPage, Coverage::EveryPage]);
    let mut pair = |class, slots, next| {
        let kv = d.add_region(KV, slots).unwrap();
        let state = d.add_region(SWA, slots).unwrap();
        d.add_pool(&PoolSpec {
            class,
            quotas: &[(kv, slots), (state, slots)],
            next,
        })
        .unwrap()
    };
    let shared = pair(PoolClass::Persistent, 2, None);
    let local = pair(PoolClass::Persistent, 1, Some(shared));
    let gpu = pair(PoolClass::Workspace, 4, Some(local));
    let (a, b) = fork(&mut d, gpu);
    for (key, dst) in [(a[0], shared), (a[1], shared), (a[2], local)] {
        let mv = transfer(&mut d, key, KV, dst);
        d.finish(mv.ticket, true).unwrap();
    }
    let mv = transfer(&mut d, a[2], SWA, local);
    let out = pressure(&mut d, local, 1);
    assert_eq!(out.progress, ReclaimProgress::Blocked);
    assert_eq!((out.blocked, out.blocked_kind), (Some(shared), Some(KV)));
    assert_eq!((out.nodes, out.pages_removed, out.freed), (1, 0, 0));
    assert_eq!(d.owner(a[2], SWA), Some(mv.src));
    assert_eq!(
        d.slot_state(mv.dst),
        Some(SlotState::Writing { pool: local })
    );
    d.finish(mv.ticket, false).unwrap();
    let out = pressure(&mut d, local, 1);
    assert_eq!((out.freed, out.pressure_pages_removed), (1, 1));
    assert_eq!(d.slot_state(mv.src), Some(SlotState::Free));
    assert_eq!(d.query(&b, KindSet::new()).deepest, 3);
    assert_eq!(d.pool_stats(shared).parked, 0);
}

#[test]
fn busy_hot_reader_shares_the_source_scan_budget_with_the_lru() {
    let mut d = Directory::new(&[Coverage::EveryPage]);
    let source = tier(&mut d, PoolClass::Workspace, 64, None);
    let other = tier(&mut d, PoolClass::Workspace, 4, None);
    let keys = extend(&[], 17, 1);
    publish(&mut d, source, &keys);
    let reader = admit(&mut d, source, &keys, 1, 0);
    let writer = admit(&mut d, other, &keys, 1, 0);
    d.finish(d.lease(writer).unwrap().ticket().unwrap(), true)
        .unwrap();
    assert_eq!(d.retain_hot_prefix(reader).unwrap(), 1);
    publish(&mut d, source, &extend(&[], 18, 1));
    let busy = reclaim_one(&mut d, source);
    assert_eq!((busy.nodes, busy.freed), (1, 0));
    let idle = reclaim_one(&mut d, source);
    assert_eq!((idle.nodes, idle.freed), (1, 1));
    d.release(reader).unwrap();
    d.release(writer).unwrap();
    d.check_invariants().unwrap();
}

#[test]
fn unlinking_the_parked_head_resumes_at_the_active_tail() {
    let mut d = Directory::new(&[Coverage::EveryPage]);
    let host = tier(&mut d, PoolClass::Persistent, 3, None);
    let gpu = tier(&mut d, PoolClass::Workspace, 3, Some(host));
    let a = extend(&[], 31, 1);
    let b = extend(&[], 32, 1);
    let c = extend(&[], 33, 1);
    publish(&mut d, gpu, &a);
    publish(&mut d, gpu, &b);
    d.sync_reclaim(gpu.0, KV, 2);
    publish(&mut d, gpu, &c);
    let mut moves = Vec::new();
    let req = Reclaim {
        target_free: 1,
        ..request(gpu)
    };
    let blocked = d.reclaim_reachable(&req, None, &mut moves, &|_, _| false);
    assert_eq!(blocked.progress, ReclaimProgress::Blocked);
    let pin = d.pin_prefix(&b, 1).unwrap();
    d.check_invariants().unwrap();
    let next = d.reclaim(&req, &mut moves);
    assert_eq!(next.moves, 1);
    assert_eq!(moves[0].src, d.owner(c[0], KV).unwrap());
    d.finish(moves[0].ticket, true).unwrap();
    d.unpin_prefix(pin).unwrap();
    d.check_invariants().unwrap();
}

#[test]
fn blocked_parked_tail_resumes_on_active_chain_without_reordering() {
    let mut d = Directory::new(&[Coverage::EveryPage]);
    let host = tier(&mut d, PoolClass::Persistent, 2, None);
    let gpu = tier(&mut d, PoolClass::Workspace, 1, Some(host));
    let a = extend(&[], 31, 1);
    let b = extend(&[], 32, 1);
    publish(&mut d, gpu, &a);
    d.sync_reclaim(gpu.0, KV, 1);
    let second = d.add_region(KV, 1).unwrap();
    d.add_pool_region(gpu, second, 1).unwrap();
    publish(&mut d, gpu, &b);
    let req = Reclaim {
        pool: gpu,
        kind: KV,
        target_free: 1,
        max_nodes: 1,
    };
    let mut moves = Vec::new();
    let reachable = |src, _| src == second;
    let closed = d.reclaim_reachable(
        &Reclaim {
            max_nodes: u32::MAX,
            ..req
        },
        None,
        &mut moves,
        &|_, _| false,
    );
    assert_eq!(
        (closed.nodes, closed.progress),
        (2, ReclaimProgress::Blocked)
    );
    assert_eq!(
        (closed.freed, closed.pages_removed, closed.moves),
        (0, 0, 0)
    );
    let first = d.reclaim_reachable(&req, None, &mut moves, &reachable);
    assert_eq!(first.progress, ReclaimProgress::Blocked);
    assert_eq!(
        (first.nodes, first.blocked, first.blocked_kind),
        (1, Some(host), Some(KV))
    );
    assert_eq!((first.pages_removed, first.freed, first.moves), (0, 0, 0));
    d.check_invariants().unwrap();
    let next = d.reclaim_reachable(&req, None, &mut moves, &reachable);
    assert_eq!(next.progress, ReclaimProgress::Pending);
    assert_eq!((next.nodes, next.moves, next.blocked), (1, 1, None));
    assert_eq!(moves[0].src.region(), second);
    assert_eq!(d.pool_stats(gpu).parked, 1);
    d.finish(moves[0].ticket, false).unwrap();
    moves.clear();
    let retry = d.reclaim_reachable(
        &Reclaim {
            max_nodes: 2,
            ..req
        },
        None,
        &mut moves,
        &reachable,
    );
    assert_eq!((retry.nodes, retry.moves, retry.freed), (2, 1, 0));
    assert_eq!(retry.progress, ReclaimProgress::Pending);
    assert_eq!(
        (retry.blocked, retry.blocked_kind, retry.blocked_bytes),
        (None, None, None)
    );
    d.finish(moves[0].ticket, true).unwrap();
    assert_eq!(d.available(gpu, KV), 1);
    d.check_invariants().unwrap();
}

#[test]
fn idle_time_survives_migration_and_expires_at_the_threshold() {
    let (mut d, w) = setup(true);
    let host = d.pool_next(w).unwrap();
    let r = d.add_region(KV, 64).unwrap();
    let cold = d
        .add_pool(&PoolSpec {
            class: PoolClass::Persistent,
            quotas: &[(r, 64)],
            next: None,
        })
        .unwrap();
    d.set_pool_next(host, Some(cold)).unwrap();
    d.test_tick = Some(1);
    limit(&mut d, 10);
    let keys = extend(&[], 1, 3);
    publish(&mut d, w, &keys);
    d.test_tick = Some(10);
    let mut moves = Vec::new();
    assert_eq!(d.reclaim(&request(w), &mut moves).moves, 3);
    d.test_tick = Some(11);
    d.finish(moves[0].ticket, true).unwrap();
    assert_eq!(d.query(&keys, KindSet::new()).deepest, 3);
    let pin = d.pin_prefix(&keys, 3).unwrap();
    assert_eq!(reclaim_one(&mut d, host).nodes, 0);
    d.unpin_prefix(pin).unwrap();
    let r = reclaim_one(&mut d, host);
    assert_eq!((r.freed, r.pages_removed, r.tickets), (3, 3, 0));
    assert_eq!(d.eviction_stats(w).discard_requests, 0);
    assert_eq!(d.eviction_stats(host).discard_pages, 3);
    assert_eq!(d.pool_stats(cold).used, 0);
}

#[test]
fn enabling_and_retuning_respect_lease_release_and_rollback() {
    let (mut d, w) = setup(true);
    let keys = extend(&[], 2, 1);
    publish(&mut d, w, &keys);
    d.test_tick = Some(100);
    limit(&mut d, 10);
    assert_eq!(d.sync_reclaim(w.0, KV, 64), 0);
    d.test_tick = Some(125);
    let lease = admit(&mut d, w, &keys, 1, 0);
    d.release(lease).unwrap();
    d.test_tick = Some(130);
    assert_eq!(d.sync_reclaim(w.0, KV, 64), 0);
    limit(&mut d, 0);
    d.test_tick = Some(200);
    limit(&mut d, 30);
    assert_eq!(d.sync_reclaim(w.0, KV, 64), 0);
    d.test_tick = Some(210);
    limit(&mut d, 10);
    assert!(
        d.admit(&Admit {
            workspace: w,
            keys: &keys,
            use_pages: 1,
            new_pages: 65,
            need: KindSet::new(),
            private: &[],
            accounted: 0,
        })
        .is_err()
    );
    let lease = admit(&mut d, w, &[], 0, 64);
    assert_eq!(d.eviction_stats(w).discard_leaves, 1);
    assert!(d.lookup(keys[0]).is_none());
    d.release(lease).unwrap();
    d.check_invariants().unwrap();
}

#[test]
fn expired_leaf_preserves_a_full_destination() {
    let (mut d, w) = setup(true);
    let host = d.pool_next(w).unwrap();
    let resident = extend(&[], 3, 64);
    publish(&mut d, w, &resident);
    let mut moves = Vec::new();
    d.reclaim(&request(w), &mut moves);
    d.finish(moves[0].ticket, true).unwrap();
    d.test_tick = Some(1);
    limit(&mut d, 1);
    publish(&mut d, w, &extend(&[], 4, 2));
    d.test_tick = Some(2);
    let r = reclaim_one(&mut d, w);
    assert_eq!((r.freed, r.pages_removed, r.blocked), (2, 2, None));
    assert_eq!(d.query(&resident, KindSet::new()).deepest, 64);
    assert_eq!(d.pool_stats(host).used, 64);
}

#[test]
fn split_and_merge_preserve_demand_across_branches() {
    let (mut d, w) = setup(true);
    d.test_tick = Some(1);
    limit(&mut d, 10);
    let a = extend(&[], 5, 4);
    publish(&mut d, w, &a);
    d.test_tick = Some(12);
    let b = extend(&a[..2], 6, 1);
    let lease = admit(&mut d, w, &b, 2, 1);
    seal_all(&mut d, lease, &b[2..]);
    assert_eq!(d.nodes[node_of(&d, a[0]) as usize].last_used, 1);
    d.release(lease).unwrap();
    assert_eq!(reclaim_one(&mut d, w).pages_removed, 2);
    assert_eq!(d.query(&b, KindSet::new()).deepest, 3);
    assert_eq!(d.node_count(), 1);
    assert_eq!(d.sync_reclaim(w.0, KV, 64), 0);
    d.test_tick = Some(22);
    assert_eq!(reclaim_one(&mut d, w).pages_removed, 3);
}

#[test]
fn partial_move_and_foreign_owners_fall_back_without_losing_tickets() {
    let (mut d, w) = setup(true);
    d.test_tick = Some(0);
    limit(&mut d, 10);
    let keys = extend(&[], 7, 4);
    publish(&mut d, w, &keys);
    let mut moves = Vec::new();
    let step = |d: &mut Directory, moves: &mut Vec<Move>| {
        moves.clear();
        let r = d.reclaim_bounded(&request(w), None, 1, moves, &|_, _| true);
        assert_eq!((r.moves, r.pages_removed), (1, 0));
        d.check_invariants().unwrap();
        moves[0].ticket
    };
    let first = step(&mut d, &mut moves);
    d.test_tick = Some(11);
    let second = step(&mut d, &mut moves);
    d.finish(second, true).unwrap();
    d.finish(first, false).unwrap();
    let third = step(&mut d, &mut moves);
    d.finish(third, true).unwrap();
    assert_eq!(d.eviction_stats(w).discard_fallbacks, 2);
    assert_eq!(d.query(&keys, KindSet::new()).deepest, 4);
    d.check_invariants().unwrap();
}

struct DropShort;
impl EvictionPolicy for DropShort {
    fn decide(&self, c: &EvictionCandidate) -> EvictionAction {
        if c.pages < 3 {
            EvictionAction::TryDiscard
        } else {
            EvictionAction::FollowChain
        }
    }
}

#[test]
fn custom_policy_preserves_nonleaf_and_follows_chain() {
    let (mut d, w) = setup(true);
    let host = d.pool_next(w).unwrap();
    let prefix = extend(&[], 8, 1);
    publish(&mut d, w, &prefix);
    let mut moves = Vec::new();
    d.reclaim(&request(w), &mut moves);
    let t = moves[0].ticket;
    for tag in [9, 10] {
        let branch = extend(&prefix, tag, 1);
        let l = admit(&mut d, w, &branch, 1, 1);
        seal_all(&mut d, l, &branch[1..]);
        d.release(l).unwrap();
    }
    d.finish(t, true).unwrap();
    let r = d.add_region(KV, 64).unwrap();
    let cold = d
        .add_pool(&PoolSpec {
            class: PoolClass::Persistent,
            quotas: &[(r, 64)],
            next: None,
        })
        .unwrap();
    d.set_pool_next(host, Some(cold)).unwrap();
    d.set_eviction_policy(Some(Box::new(DropShort)));
    moves.clear();
    assert_eq!(d.reclaim(&request(host), &mut moves).moves, 1);
    assert_eq!(d.eviction_stats(host).discard_fallbacks, 1);
    d.finish(moves[0].ticket, true).unwrap();
    assert_eq!(d.query(&prefix, KindSet::new()).deepest, 1);
    d.check_invariants().unwrap();
}

#[test]
fn downstream_merge_rechecks_the_surviving_child_under_scan_budget() {
    struct DropLong;
    impl EvictionPolicy for DropLong {
        fn decide(&self, c: &EvictionCandidate) -> EvictionAction {
            if c.pages > 1 {
                EvictionAction::TryDiscard
            } else {
                EvictionAction::FollowChain
            }
        }
    }
    let (mut d, w) = setup(false);
    let r = d.add_region(KV, 1).unwrap();
    let host = d
        .add_pool(&PoolSpec {
            class: PoolClass::Persistent,
            quotas: &[(r, 1)],
            next: None,
        })
        .unwrap();
    d.set_pool_next(w, Some(host)).unwrap();
    let a = extend(&[], 11, 2);
    let b = extend(&a[..1], 12, 1);
    publish(&mut d, w, &a);
    let lease = admit(&mut d, w, &b, 1, 1);
    seal_all(&mut d, lease, &b[1..]);
    d.release(lease).unwrap();
    d.set_eviction_policy(Some(Box::new(DropLong)));
    let mut moves = Vec::new();
    assert_eq!(d.reclaim(&request(w), &mut moves).moves, 1);
    d.finish(moves[0].ticket, true).unwrap();
    let child = node_of(&d, b[1]);
    let step = reclaim_one(&mut d, w);
    assert_eq!((step.nodes, step.pages_removed, step.freed), (1, 1, 0));
    assert_eq!(child, node_of(&d, b[1]));
    assert_eq!(segment(&d, child), (0, 2));
    assert_eq!(reclaim_one(&mut d, w).pages_removed, 2);
    assert_eq!(d.eviction_stats(w).policy_evaluations, 3);
}

#[test]
fn lru_k_protects_reused_shared_prefix_from_one_off_bursts_and_decays_when_abandoned() {
    let (mut d, w) = setup(false);
    // Publish a hot shared prefix and reuse it twice so its hit count reaches 2.
    let hot = extend(&[], 100, 4);
    publish(&mut d, w, &hot);
    for _ in 0..2 {
        let l = admit(&mut d, w, &hot, 4, 0);
        d.release(l).unwrap();
    }
    // Follow with two one-off long-tail segments (hits == 0) that push `hot` to the LRU tail.
    let one_off_1 = extend(&[], 200, 4);
    let one_off_2 = extend(&[], 201, 4);
    publish(&mut d, w, &one_off_1);
    publish(&mut d, w, &one_off_2);

    // Reclaiming 1 node must evict `one_off_1` first while keeping `hot` resident.
    let r1 = reclaim_one(&mut d, w);
    assert_eq!(r1.pages_removed, 4);
    assert_eq!(d.query(&hot, KindSet::new()).deepest, 4);
    assert_eq!(d.query(&one_off_1, KindSet::new()).deepest, 0);
    d.check_invariants().unwrap();

    // Reclaiming a second node evicts `one_off_2`, still protecting `hot` (hits decayed 2 -> 1 -> 0).
    let r2 = reclaim_one(&mut d, w);
    assert_eq!(r2.pages_removed, 4);
    assert_eq!(d.query(&hot, KindSet::new()).deepest, 4);
    assert_eq!(d.query(&one_off_2, KindSet::new()).deepest, 0);
    d.check_invariants().unwrap();

    // Once `hot` has aged down to 0 hits, a subsequent one-off will no longer be evicted ahead of it.
    let one_off_3 = extend(&[], 202, 4);
    publish(&mut d, w, &one_off_3);
    let r3 = reclaim_one(&mut d, w);
    assert_eq!(r3.pages_removed, 4);
    assert_eq!(d.query(&hot, KindSet::new()).deepest, 0);
    assert_eq!(d.query(&one_off_3, KindSet::new()).deepest, 4);
    d.check_invariants().unwrap();
}

#[test]
fn large_allocations_prefer_contiguous_physical_slot_runs() {
    let (mut d, w) = setup(false);
    // Allocate and release a few small fragmented leases first.
    let mut small = Vec::new();
    for _ in 0..4 {
        small.push(admit(&mut d, w, &[], 0, 2));
    }
    d.release(small[1]).unwrap();
    d.release(small[3]).unwrap();

    // A large allocation (>= 16 pages) grabs a strictly contiguous fresh run rather than
    // fragmenting across the released small holes.
    let large = admit(&mut d, w, &[], 0, 24);
    let slots: Vec<u32> = d
        .lease(large)
        .unwrap()
        .table(KV)
        .unwrap()
        .iter()
        .map(|s| s.index())
        .collect();
    assert_eq!(slots.len(), 24);
    assert!(
        slots.windows(2).all(|w| w[0] + 1 == w[1]),
        "expected contiguous fresh run, got {slots:?}"
    );
    d.release(small[0]).unwrap();
    d.release(small[2]).unwrap();
    d.release(large).unwrap();
    d.check_invariants().unwrap();

    // Even when reusing recycled slots after the fresh cursor is exhausted, large
    // allocations return sorted ascending physical runs instead of LIFO-reversed lists.
    let fill = admit(&mut d, w, &[], 0, 64);
    let fill_slots: Vec<u32> = d
        .lease(fill)
        .unwrap()
        .table(KV)
        .unwrap()
        .iter()
        .map(|s| s.index())
        .collect();
    assert_eq!(fill_slots.len(), 64);
    assert!(
        fill_slots.windows(2).all(|w| w[0] < w[1]),
        "expected strictly ascending recycled slots, got {fill_slots:?}"
    );
    d.release(fill).unwrap();
    d.check_invariants().unwrap();
}

#[test]
fn one_move_budget_recovers_both_columns_after_a_partial_failure() {
    for fail_first in [false, true] {
        let mut d = Directory::new(&[Coverage::EveryPage, Coverage::EveryPage]);
        let mut pair = |class, next| {
            let kv = d.add_region(KV, 1).unwrap();
            let state = d.add_region(SWA, 1).unwrap();
            d.add_pool(&PoolSpec {
                class,
                quotas: &[(kv, 1), (state, 1)],
                next,
            })
            .unwrap()
        };
        let host = pair(PoolClass::Persistent, None);
        let gpu = pair(PoolClass::Workspace, Some(host));
        let key = PageKey(9);
        publish(&mut d, gpu, &[key]);
        let waiter = admit(&mut d, gpu, &[], 0, 0);
        let schedule = |d: &mut Directory, kind| {
            let mut moves = vec![];
            let req = Reclaim {
                pool: gpu,
                kind,
                target_free: 1,
                max_nodes: 1,
            };
            let r = d.reclaim_bounded(&req, None, 1, &mut moves, &|_, _| true);
            assert_eq!((r.nodes, r.moves, r.tickets, r.freed), (1, 1, 1, 0));
            d.check_invariants().unwrap();
            moves[0]
        };
        let first = schedule(&mut d, KV);
        let remaining = if first.kind == KV { SWA } else { KV };
        let second = schedule(&mut d, remaining);
        assert_eq!(second.kind, remaining);
        assert_eq!(d.pool_stats(gpu).evacuating, 2);
        assert_eq!(d.pool_stats(host).used, 2);
        let (failed, done) = if fail_first {
            (first, second)
        } else {
            (second, first)
        };
        d.finish(second.ticket, fail_first).unwrap();
        d.finish(first.ticket, !fail_first).unwrap();
        assert_eq!(d.owner(key, done.kind), Some(done.dst));
        assert_eq!(d.owner(key, failed.kind), Some(failed.src));

        // Growth needs every component. A free first column must stay free
        // across attempts until the second copy is confirmed.
        assert!(matches!(d.grow(waiter, 1), Err(Error::Exhausted { .. })));
        assert_eq!(d.available(gpu, done.kind), 1);
        let retry = schedule(&mut d, failed.kind);
        assert_eq!(retry.src, failed.src);
        assert_eq!(retry.dst, failed.dst);
        assert_eq!(d.finish(failed.ticket, true), Err(Error::UnknownTicket));
        assert!(matches!(d.grow(waiter, 1), Err(Error::Exhausted { .. })));
        for k in [KV, SWA] {
            assert!(d.lease(waiter).unwrap().table(k).unwrap().is_empty());
        }
        d.finish(retry.ticket, true).unwrap();
        d.grow(waiter, 1).unwrap();
        d.release(waiter).unwrap();
        let replacement = admit(&mut d, gpu, &[], 0, 1);
        assert_eq!(d.release(waiter), Err(Error::UnknownLease));
        assert_eq!(d.pool_stats(gpu).used, 2);
        d.release(replacement).unwrap();
        assert_eq!(d.pool_stats(gpu).used, 0);
        assert_eq!(d.pool_stats(host).used, 2);
        assert_eq!(d.query(&[key], KindSet::new()).usable, 1);
        d.check_invariants().unwrap();
    }
}

#[test]
fn queued_prefix_pins_do_not_block_reclaim_of_an_independent_workspace_leaf() {
    let FullChain {
        mut d,
        gpu,
        local,
        shared,
        a,
        b,
        other,
    } = full_chain();
    let pa = d.pin_prefix(&a, 3).unwrap();
    let pb = d.pin_prefix(&b, 3).unwrap();
    let req = Admit {
        keys: &a,
        use_pages: 3,
        workspace: gpu,
        need: KindSet::new(),
        new_pages: 0,
        private: &[],
        accounted: 0,
    };
    assert!(matches!(d.admit(&req), Err(Error::Exhausted { .. })));
    // The two host pages shared by both waiting jobs need two workspace
    // slots. Only the independent two-page leaf is idle.
    for p in [local, shared] {
        assert_eq!(
            pressure(&mut d, p, 1).progress,
            ReclaimProgress::NoCandidate
        );
    }
    let reclaimed = pressure(&mut d, gpu, 2);
    assert_eq!(reclaimed.progress, ReclaimProgress::Ready);
    assert_eq!((reclaimed.freed, reclaimed.pressure_pages_removed), (2, 2));
    assert_eq!(d.query(&other, KindSet::new()).deepest, 0);
    for path in [&a, &b] {
        assert_eq!(d.query(path, KindSet::new()).deepest, 3);
    }
    let lease = d.admit(&req).unwrap();
    d.finish(d.lease(lease).unwrap().ticket().unwrap(), true)
        .unwrap();
    d.release(lease).unwrap();
    d.unpin_prefix(pa).unwrap();
    d.unpin_prefix(pb).unwrap();
    d.check_invariants().unwrap();
}

#[test]
fn inbound_reservations_alone_do_not_trigger_pressure_discard() {
    let mut d = Directory::new(&[Coverage::EveryPage]);
    let host = tier(&mut d, PoolClass::Persistent, 1, None);
    let producer = tier(&mut d, PoolClass::Workspace, 1, Some(host));
    let waiting = tier(&mut d, PoolClass::Workspace, 1, Some(host));
    let a = PageKey(1);
    let b = PageKey(2);
    publish(&mut d, producer, &[a]);
    publish(&mut d, waiting, &[b]);
    let incoming = transfer(&mut d, a, KV, host);
    let blocked = pressure(&mut d, waiting, 1);
    assert_eq!(blocked.progress, ReclaimProgress::Blocked);
    assert_eq!((blocked.pages_removed, blocked.blocked), (0, Some(host)));
    d.finish(incoming.ticket, false).unwrap();
    let mut moves = Vec::new();
    let req = Reclaim {
        target_free: 1,
        ..request(waiting)
    };
    let retry = d.reclaim(&req, &mut moves);
    assert_eq!((retry.moves, retry.pages_removed), (1, 0));
    d.finish(moves[0].ticket, true).unwrap();
    assert_eq!(d.owner(b, KV), Some(moves[0].dst));
    d.check_invariants().unwrap();
}
