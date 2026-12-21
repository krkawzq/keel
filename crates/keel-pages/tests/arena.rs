//! Model checks for contiguous storage and its interaction with directory leases.
use keel_pages::{
    Admit, Coverage, Directory, Error, Evacuate, KindId, KindSet, PageKey, PoolClass, PoolId,
    PoolSpec, Reclaim, ReclaimProgress, RegionId, SlotId,
    pool::{Span, VarByteArena},
};

const KV: KindId = KindId(0);

#[test]
fn allocator_matches_a_bitmap_with_fragmentation_and_reused_descriptors() {
    let mut arena = VarByteArena::new(32, 512, 8, 65).unwrap();
    let mut bitmap = [false; 64];
    let mut ids = [None; 32];
    let mut seed = 11u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        seed >> 32
    };
    for step in 0..8192 {
        let index = (next() % 32) as usize;
        if let Some(id) = ids[index].take() {
            let span = arena.span(id).unwrap();
            let start = span.offset as usize / 8;
            bitmap[start..start + span.capacity.div_ceil(8) as usize].fill(false);
            assert!(arena.release(id));
            assert!(!arena.release(id));
            assert!(arena.commit(id, 1).is_none());
        } else {
            let capacity = next() % 65 + 1;
            let fits = bitmap
                .windows(capacity.div_ceil(8) as usize)
                .any(|b| b.iter().all(|&v| !v));
            assert_eq!(arena.can_fit(capacity), fits, "step {step}");
            let alloc = arena.reserve(index as u32, capacity);
            assert_eq!(alloc.is_some(), fits);
            if let Some(id) = alloc {
                ids[index] = Some(id);
                assert!(arena.reserve(index as u32, 1).is_none());
                assert!(arena.commit(id, capacity + 1).is_none());
                let len = 1 + next() % capacity;
                let span = arena.commit(id, len).unwrap();
                assert!(arena.commit(id, len).is_none());
                let start = span.offset as usize / 8;
                let occupied = &mut bitmap[start..start + span.capacity.div_ceil(8) as usize];
                assert!(!occupied.iter().any(|&v| v));
                occupied.fill(true);
            }
        }
        arena.check_invariants().unwrap();
        assert_eq!(
            arena.stats().free_bytes,
            bitmap.iter().filter(|&&v| !v).count() as u64 * 8
        );
    }
}

#[test]
fn bounds_alignment_and_generations() {
    assert!(VarByteArena::new(1, 128, 3, 128).is_none());
    assert!(VarByteArena::new(1, u64::MAX, 2, u64::MAX).is_none());
    let mut arena = VarByteArena::new(2, 257, 64, 128).unwrap();
    assert_eq!(arena.stats().capacity_bytes, 256);
    assert!(arena.reserve(2, 1).is_none());
    assert!(!arena.can_fit(0));
    let old = arena.reserve(0, 128).unwrap();
    let mut unrelated = VarByteArena::new(2, 257, 64, 128).unwrap();
    let other = unrelated.reserve(0, 128).unwrap();
    assert!(!arena.release(other));
    assert!(!unrelated.release(old));
    assert!(arena.release(old));
    let new = arena.reserve(0, 128).unwrap();
    assert!(!arena.release(old));
    assert!(arena.commit(old, 100).is_none());
    assert_eq!(arena.commit(new, 1).unwrap().len, 1);
    assert_eq!(arena.stats().largest_free, 192);
    arena.check_invariants().unwrap();
}

fn add_pool(
    d: &mut Directory,
    class: PoolClass,
    next: Option<PoolId>,
    bytes: u64,
) -> (PoolId, RegionId) {
    let r = d.add_region(KV, 8).unwrap();
    d.configure_arena(r, bytes, 8, 64).unwrap();
    let p = d
        .add_pool(&PoolSpec {
            class,
            next,
            quotas: &[(r, 8)],
        })
        .unwrap();
    (p, r)
}

fn admit(w: PoolId, keys: &[PageKey], new_pages: u32) -> Admit<'_> {
    Admit {
        keys,
        use_pages: keys.len() as u32,
        need: KindSet::new(),
        workspace: w,
        new_pages,
        private: &[],
        accounted: 0,
    }
}

fn write(d: &mut Directory, w: PoolId, keys: &[PageKey], sizes: &[u64]) {
    let lease = d.admit(&admit(w, &[], 1)).unwrap();
    for (i, (&key, &size)) in keys.iter().zip(sizes).enumerate() {
        if i > 0 {
            d.grow(lease, 1).unwrap();
        }
        let slot = d.lease(lease).unwrap().table(KV).unwrap()[i];
        assert_eq!(d.span(slot).unwrap().len, 0);
        assert_eq!(d.seal(lease, key, &[]), Err(Error::InvalidSpan(slot)));
        d.commit_span(lease, slot, d.span(slot).unwrap().generation, size)
            .unwrap();
        assert!(
            d.commit_span(lease, slot, d.span(slot).unwrap().generation, size)
                .is_err()
        );
        d.seal(lease, key, &[]).unwrap();
        assert!(d.reopen_span(lease, slot).is_err());
        d.check_invariants().unwrap();
    }
    d.release(lease).unwrap();
}

fn reclaim(pool: PoolId) -> Reclaim {
    Reclaim {
        pool,
        kind: KV,
        target_free: 1,
        max_nodes: 16,
    }
}

#[test]
fn partial_grant_rolls_back_then_exact_fills_share_the_last_hole() {
    let mut d = Directory::new(&[Coverage::EveryPage]);
    let (a, src) = add_pool(&mut d, PoolClass::Workspace, None, 160);
    let (b, dst) = add_pool(&mut d, PoolClass::Workspace, None, 80);
    let keys = [PageKey(1), PageKey(2)];
    write(&mut d, a, &keys, &[20, 49]);
    let before = d.arena_stats(src);
    // 24 + 56 aligned bytes fit, but an additional write needs 64.
    assert!(matches!(
        d.admit(&admit(b, &keys, 1)),
        Err(Error::Exhausted { .. })
    ));
    assert_eq!(d.arena_stats(dst).unwrap().reserved_bytes, 0);
    assert_eq!(d.arena_stats(src), before);
    d.check_invariants().unwrap();
    let first = d.admit(&admit(b, &keys, 0)).unwrap();
    let ticket = d.lease(first).unwrap().ticket().unwrap();
    let second = d.admit(&admit(b, &keys, 0)).unwrap();
    assert_eq!(d.lease(second).unwrap().ticket(), None);
    assert_eq!(d.arena_stats(dst).unwrap().reserved_bytes, 80);
    assert_eq!(d.arena_stats(dst).unwrap().valid_bytes, 69);
    d.release(first).unwrap();
    d.finish(ticket, false).unwrap();
    assert_eq!(d.arena_stats(dst).unwrap().reserved_bytes, 80);
    d.release(second).unwrap();
    assert_eq!(d.arena_stats(dst).unwrap().reserved_bytes, 0);
    d.check_invariants().unwrap();
    let retry = d.admit(&admit(b, &keys, 0)).unwrap();
    d.finish(d.lease(retry).unwrap().ticket().unwrap(), true)
        .unwrap();
    d.release(retry).unwrap();
    assert_eq!(d.arena_stats(src).unwrap().reserved_bytes, 0);
    assert_eq!(d.arena_stats(dst).unwrap().reserved_bytes, 80);
    d.check_invariants().unwrap();
}

#[test]
fn move_fences_and_snapshot_rebuild_preserve_exact_ranges() {
    let fresh = || {
        let mut d = Directory::new(&[Coverage::EveryPage]);
        let (h, dst) = add_pool(&mut d, PoolClass::Persistent, None, 80);
        let (w, src) = add_pool(&mut d, PoolClass::Workspace, Some(h), 88);
        (d, h, dst, w, src)
    };
    let (mut d, h, dst, w, src) = fresh();
    let keys = [PageKey(1), PageKey(2)];
    write(&mut d, w, &keys, &[20, 49]);
    let mut moves = Vec::new();
    let out = d.reclaim(&reclaim(w), &mut moves);
    assert_eq!(out.progress, ReclaimProgress::Pending);
    assert_eq!(out.freed, 0);
    assert_eq!(moves.len(), 2);
    for m in &moves {
        let len = [20, 49][m.page as usize];
        assert_eq!(m.kind, KV);
        assert_eq!(d.owner(keys[m.page as usize], m.kind), Some(m.src));
        assert_eq!(d.span(m.dst).unwrap().len, len);
        assert_eq!(d.span(m.src).unwrap().len, len);
    }
    assert_eq!(d.byte_quota(w, src).unwrap().evacuating, 80);
    assert!(!d.can_fit(w, KV, 64));
    d.finish(moves[0].ticket, false).unwrap();
    assert_eq!(d.arena_stats(dst).unwrap().reserved_bytes, 0);
    moves.clear();
    d.reclaim(&reclaim(w), &mut moves);
    d.finish(moves[0].ticket, true).unwrap();
    assert_eq!(d.arena_stats(src).unwrap().free_bytes, 88);
    d.check_invariants().unwrap();
    let entries: Vec<_> = d.snapshot(|p| p == h).unwrap().collect();
    let (mut restored, ..) = fresh();
    let report = restored.restore(&entries).unwrap();
    assert_eq!((report.rejected, report.copies), (0, 2));
    for e in &entries {
        let restored_span = restored.span(e.slot).unwrap();
        assert_ne!(restored_span.generation, 0);
        assert_eq!(
            restored_span,
            Span {
                generation: restored_span.generation,
                ..e.span.unwrap()
            }
        );
    }
    restored.check_invariants().unwrap();
    let mut corrupt = entries;
    corrupt[1].span = corrupt[0].span;
    let (mut other, ..) = fresh();
    assert_eq!(other.restore(&corrupt).unwrap().rejected, 1);
    other.check_invariants().unwrap();
}

#[test]
fn evacuation_uses_logical_depth_and_releases_only_after_failure_is_fenced() {
    let mut d = Directory::new(&[Coverage::EveryPage]);
    let (a, src) = add_pool(&mut d, PoolClass::Workspace, None, 128);
    let (b, dst) = add_pool(&mut d, PoolClass::Persistent, None, 64);
    write(&mut d, a, &[PageKey(11), PageKey(22)], &[7, 5]);
    d.set_region_draining(src, true).unwrap();
    let mut moves = Vec::new();
    let req = Evacuate {
        region: src,
        dst_pool: b,
        cursor: 0,
        max_scan: 1,
        max_moves: 1,
        require_persistent_backup: true,
    };
    let out = d.evacuate_region(&req, &mut moves).unwrap();
    d.evacuate_region(
        &Evacuate {
            cursor: out.next_cursor,
            ..req
        },
        &mut moves,
    )
    .unwrap();
    assert_eq!(moves.iter().map(|m| m.page).collect::<Vec<_>>(), vec![0, 1]);
    d.fail_region(src);
    d.check_invariants().unwrap();
    assert_eq!(d.arena_stats(dst).unwrap().reserved_bytes, 16);
    for m in moves {
        d.finish(m.ticket, false).unwrap();
    }
    assert_eq!(d.arena_stats(dst).unwrap().reserved_bytes, 0);
    d.check_invariants().unwrap();
}

#[test]
fn state_only_exclusive_ownership_and_reopen_bound() {
    let mut d = Directory::new(&[Coverage::Boundary]);
    let (w, r) = add_pool(&mut d, PoolClass::Workspace, None, 64);
    let req = Admit {
        private: &[(KV, 1)],
        ..admit(w, &[], 0)
    };
    let id = d.admit(&req).unwrap();
    let slot = d.lease(id).unwrap().private()[0];
    assert_eq!(
        d.span(slot),
        Some(Span {
            generation: 1,
            offset: 0,
            len: 0,
            capacity: 64
        })
    );
    d.commit_span(id, slot, d.span(slot).unwrap().generation, 23)
        .unwrap();
    assert_eq!(
        d.reopen_span(id, slot).unwrap(),
        Span {
            generation: 2,
            offset: 0,
            len: 0,
            capacity: 23
        }
    );
    assert_eq!(d.commit_span(id, slot, 1, 8), Err(Error::InvalidSpan(slot)));
    assert!(
        d.commit_span(id, slot, d.span(slot).unwrap().generation, 24)
            .is_err()
    );
    d.commit_span(id, slot, d.span(slot).unwrap().generation, 18)
        .unwrap();
    assert_eq!(d.byte_quota(w, r).unwrap().reserved, 24);
    d.release(id).unwrap();
    let next = d.admit(&req).unwrap();
    assert_eq!(d.lease(next).unwrap().private(), &[SlotId::new(r, 0)]);
    assert_eq!(
        d.commit_span(id, slot, d.span(slot).unwrap().generation, 1),
        Err(Error::UnknownLease)
    );
    assert_eq!(d.span(slot).unwrap().len, 0);
    d.release(next).unwrap();
    assert_eq!(d.arena_stats(r).unwrap().largest_free, 64);
    d.check_invariants().unwrap();
}

#[test]
fn shared_region_relabels_the_byte_charge_without_recycling_storage() {
    let mut d = Directory::new(&[Coverage::EveryPage]);
    let region = d.add_region(KV, 8).unwrap();
    d.configure_arena(region, 128, 8, 64).unwrap();
    let host = d
        .add_pool(&PoolSpec {
            class: PoolClass::Persistent,
            next: None,
            quotas: &[(region, 4)],
        })
        .unwrap();
    let w = d
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            next: Some(host),
            quotas: &[(region, 4)],
        })
        .unwrap();
    assert_eq!(d.pool_kind_quota(w, KV), 4);
    assert_eq!(d.writable_capacity(w, KV), 1);
    write(&mut d, w, &[PageKey(1)], &[17]);
    let before = d.arena_stats(region).unwrap();
    let mut moves = Vec::new();
    let out = d.reclaim(&reclaim(w), &mut moves);
    assert_eq!(out.progress, ReclaimProgress::Ready);
    assert!(moves.is_empty());
    assert_eq!(d.byte_quota(host, region).unwrap().reserved, 24);
    assert_eq!(d.byte_quota(w, region).unwrap().reserved, 0);
    assert_eq!(before, d.arena_stats(region).unwrap());
    assert!(d.can_fit(w, KV, 64));
    assert!(!d.can_fit(host, KV, 64));
    d.check_invariants().unwrap();
}

#[test]
fn contiguous_space_controls_reclaim_and_impossible_requests_preserve_data() {
    let mut d = Directory::new(&[Coverage::EveryPage]);
    let (w, r) = add_pool(&mut d, PoolClass::Workspace, None, 128);
    let keys = [PageKey(1), PageKey(2)];
    write(&mut d, w, &keys, &[24, 33]);
    let mut moves = Vec::new();
    let out = d.reclaim_for(&reclaim(w), 65, &mut moves);
    assert_eq!(out.progress, ReclaimProgress::Impossible);
    assert_eq!(d.page_count(), 2);
    assert_eq!(
        d.reclaim_for(&reclaim(w), 48, &mut moves).progress,
        ReclaimProgress::Ready
    );
    assert_eq!(d.page_count(), 2);
    // Split a single physical range into pinned and unpinned objects.
    let pin = d.pin_prefix(&keys, 2).unwrap();
    let held = d.admit(&admit(w, &keys, 1)).unwrap();
    let suffix = d.lease(held).unwrap().table(KV).unwrap()[2];
    d.commit_span(held, suffix, d.span(suffix).unwrap().generation, 48)
        .unwrap();
    d.seal(held, PageKey(3), &[]).unwrap();
    assert_eq!(
        d.reclaim_for(&reclaim(w), 32, &mut moves).progress,
        ReclaimProgress::NoCandidate
    );
    d.release(held).unwrap();
    d.unpin_prefix(pin).unwrap();
    let probe = d.reclaim_for(
        &Reclaim {
            max_nodes: 0,
            ..reclaim(w)
        },
        32,
        &mut moves,
    );
    assert_eq!(probe.progress, ReclaimProgress::Yield);
    assert_eq!(
        d.reclaim_for(&reclaim(w), 32, &mut moves).progress,
        ReclaimProgress::Ready
    );
    assert_eq!(d.arena_stats(r).unwrap().largest_free, 128);
    d.check_invariants().unwrap();
}

#[test]
fn mixed_components_unwind_without_consuming_a_fill_or_a_private_grant() {
    let state = KindId(1);
    let mut d = Directory::new(&[Coverage::EveryPage, Coverage::Boundary]);
    let mut make_pool = |bytes| {
        let pages = d.add_region(KV, 4).unwrap();
        let states = d.add_region(state, 2).unwrap();
        d.configure_arena(states, bytes, 16, 64).unwrap();
        d.add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            next: None,
            quotas: &[(pages, 4), (states, 2)],
        })
        .unwrap()
    };
    let p = make_pool(128);
    let q = make_pool(64);
    let src = d
        .admit(&Admit {
            private: &[(state, 2)],
            ..admit(p, &[], 1)
        })
        .unwrap();
    let slot = d.lease(src).unwrap().private()[0];
    d.commit_span(src, slot, d.span(slot).unwrap().generation, 8)
        .unwrap();
    let other = d.lease(src).unwrap().private()[1];
    d.commit_span(src, other, d.span(other).unwrap().generation, 16)
        .unwrap();
    assert_eq!(
        d.seal(src, PageKey(1), &[slot, other]),
        Err(Error::InvalidSpan(other))
    );
    assert_eq!(d.lease(src).unwrap().depth(), 0);
    d.check_invariants().unwrap();
    d.seal(src, PageKey(1), &[slot]).unwrap();
    d.release(src).unwrap();
    let keys = [PageKey(1)];
    let req = Admit {
        private: &[(state, 1)],
        need: [state].into_iter().collect(),
        ..admit(q, &keys, 1)
    };
    assert!(matches!(d.admit(&req),Err(Error::Exhausted{kind,..}) if kind==state));
    assert_eq!(d.pool_stats(q).used, 0);
    d.check_invariants().unwrap();
    let dst = d
        .admit(&Admit {
            private: &[],
            ..req
        })
        .unwrap();
    assert_eq!(d.lease(dst).unwrap().loads().len(), 2);
    let ticket = d.lease(dst).unwrap().ticket().unwrap();
    d.finish(ticket, true).unwrap();
    d.release(dst).unwrap();
    d.check_invariants().unwrap();
}

#[test]
fn failed_multi_fill_reclaims_after_rollback_and_skips_unreachable_arenas() {
    let mut d = Directory::new(&[Coverage::EveryPage]);
    let (source, _) = add_pool(&mut d, PoolClass::Workspace, None, 128);
    let keys = [PageKey(30), PageKey(31)];
    write(&mut d, source, &keys, &[48, 48]);
    let (host, unreachable) = add_pool(&mut d, PoolClass::Persistent, None, 512);
    let reachable = d.add_region(KV, 2).unwrap();
    d.configure_arena(reachable, 128, 8, 64).unwrap();
    d.add_pool_region(host, reachable, 2).unwrap();
    let (w, src) = add_pool(&mut d, PoolClass::Workspace, Some(host), 128);
    write(&mut d, w, &[PageKey(77)], &[64]);
    let Err(Error::Exhausted {
        requested,
        available,
        ..
    }) = d.admit(&admit(w, &keys, 0))
    else {
        panic!("second fill should wait for the outgoing page")
    };
    assert_eq!((requested, available), (2, 1));
    let mut moves = Vec::new();
    let need = Reclaim {
        target_free: requested,
        ..reclaim(w)
    };
    let step = d.reclaim_reachable(&need, None, &mut moves, &|s, t| {
        s == src && t != unreachable
    });
    assert_eq!(step.progress, ReclaimProgress::Pending);
    assert_eq!(moves.len(), 1);
    assert_eq!(moves[0].dst.region(), reachable);
    d.finish(moves[0].ticket, true).unwrap();
    let lease = d.admit(&admit(w, &keys, 0)).unwrap();
    let ticket = d.lease(lease).unwrap().ticket().unwrap();
    assert!(d.finish_checked(ticket, true).unwrap());
    d.release(lease).unwrap();
    d.check_invariants().unwrap();
}

#[test]
fn early_discard_releases_a_contiguous_variable_extent() {
    struct Discard;
    impl keel_pages::EvictionPolicy for Discard {
        fn decide(&self, _: &keel_pages::EvictionCandidate) -> keel_pages::EvictionAction {
            keel_pages::EvictionAction::TryDiscard
        }
    }
    let mut d = Directory::new(&[Coverage::EveryPage]);
    d.set_eviction_policy(Some(Box::new(Discard)));
    let (h, _) = add_pool(&mut d, PoolClass::Persistent, None, 80);
    let (w, _) = add_pool(&mut d, PoolClass::Workspace, Some(h), 88);
    write(&mut d, w, &[PageKey(1), PageKey(2)], &[20, 49]);
    let mut moves = Vec::new();
    let out = d.reclaim_for(&reclaim(w), 64, &mut moves);
    assert_eq!(out.progress, ReclaimProgress::Ready);
    assert_eq!((out.pages_removed, out.freed), (2, 1));
    assert!(moves.is_empty());
    assert_eq!(d.pool_stats(h).used, 0);
    d.check_invariants().unwrap();
}

#[cfg(feature = "serde")]
#[test]
fn migration_streams_variable_slots_and_closed_ranges() {
    let mut source = Directory::new(&[Coverage::EveryPage, Coverage::Boundary]);
    let (w, region) = add_pool(&mut source, PoolClass::Workspace, None, 256);
    let keys = [PageKey(1), PageKey(2)];
    write(&mut source, w, &keys, &[17, 49]);
    let lease = source.admit(&admit(w, &keys, 1)).unwrap();
    let slot = source.lease(lease).unwrap().table(KV).unwrap()[2];
    let span = source.span(slot).unwrap();
    let other = source.add_region(KindId(1), 16384).unwrap();
    source.add_pool_region(w, other, 16384).unwrap();
    let generation = source.exclude_extent(other, 10..8192).unwrap();
    // Supply enough live metadata to span multiple I/O buffers independently
    // of compression of the closed range and its adjacent free lists.
    let extra = source.add_region(KV, 4096).unwrap();
    source.configure_arena(extra, 4096 * 64, 8, 64).unwrap();
    let pool = source
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(extra, 4096)],
            next: None,
        })
        .unwrap();
    let writer = source.admit(&admit(pool, &[], 4096)).unwrap();
    let mut key = PageKey(42);
    for i in 0..4096 {
        let slot = source.lease(writer).unwrap().table(KV).unwrap()[i];
        let generation = source.span(slot).unwrap().generation;
        source.commit_span(writer, slot, generation, 32).unwrap();
        key = key.next(&[i as u32], None);
        source.seal(writer, key, &[]).unwrap();
    }
    source.release(writer).unwrap();
    let now = std::time::Instant::now();
    let mut bytes = Vec::new();
    source.migration_export_to(now, &mut bytes).unwrap();
    assert!(bytes.len() > 65536);
    let mut target = Directory::new(&[Coverage::EveryPage, Coverage::Boundary]);
    let mut input = bytes.as_slice();
    target
        .migration_import_from(&mut input, bytes.len() as u64, now)
        .unwrap();
    assert!(input.is_empty());
    assert_eq!(target.migration_export(now).unwrap(), bytes);
    assert_eq!(target.arena_stats(region), source.arena_stats(region));
    assert_eq!(target.mapping_generation(other), Some(generation));
    assert!(target.extent_closed(keel_pages::SlotId::new(other, 17)));
    target
        .commit_span(lease, slot, span.generation, 12)
        .unwrap();
    target.seal(lease, PageKey(3), &[]).unwrap();
    target.release(lease).unwrap();
    target.check_invariants().unwrap();
}

#[cfg(feature = "serde")]
#[test]
fn delta_reconciles_byte_only_charge_change() {
    let mut d = Directory::new(&[Coverage::EveryPage]);
    let (w, region) = add_pool(&mut d, PoolClass::Workspace, None, 256);
    let l = d.admit(&admit(w, &[], 1)).unwrap();
    let slot = d.lease(l).unwrap().table(KV).unwrap()[0];
    let span = d.span(slot).unwrap();
    let now = std::time::Instant::now();
    let mut b = Directory::new(d.kinds());
    b.migration_import(&d.migration_export(now).unwrap(), now)
        .unwrap();
    d.migration_start_delta().unwrap();
    d.commit_span(l, slot, span.generation, 9).unwrap();
    b.migration_apply_delta(&d.migration_delta(now).unwrap(), now)
        .unwrap();
    assert_eq!(b.arena_stats(region), d.arena_stats(region));
    assert_eq!(
        b.migration_export(now).unwrap(),
        d.migration_export(now).unwrap()
    );
    b.seal(l, PageKey(91), &[]).unwrap();
    b.release(l).unwrap();
    b.check_invariants().unwrap();
}
