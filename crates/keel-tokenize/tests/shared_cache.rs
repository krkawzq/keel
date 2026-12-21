use std::sync::Arc;
use std::time::Duration;

use keel_tokenize::{
    ChunkClass, ChunkEntry, ChunkKey, ChunkMutation, ChunkStore, HEADER_BYTES, Holder,
    RemoteCacheLimits, SharedChunkStore,
};
use keel_transport::{Fabric, FabricConfig};

fn fabric(name: &str) -> Arc<Fabric> {
    Fabric::new(FabricConfig {
        name: name.into(),
        ..FabricConfig::default()
    })
    .unwrap()
}

fn key(n: u8) -> ChunkKey {
    let mut key = [0u8; 16];
    key[0] = n;
    key
}

fn entry(seed: u32, ids: usize) -> ChunkEntry {
    ChunkEntry {
        ids: (0..ids as u32)
            .map(|i| i.wrapping_mul(31) ^ seed)
            .collect::<Vec<_>>()
            .into(),
        media: vec![seed, seed + 1].into(),
        class: ChunkClass::Shared,
        bytes: ids * 3,
    }
}

fn store(f: &Arc<Fabric>, proc: &str) -> SharedChunkStore {
    SharedChunkStore::new(
        f.clone(),
        proc.into(),
        format!("loopback:{}", f.name()),
        8 << 20,
        Duration::from_secs(5),
    )
    .unwrap()
}

fn lookup(store: &SharedChunkStore, k: ChunkKey) -> Option<Arc<ChunkEntry>> {
    let mut out = Vec::new();
    store.get(&[k], &mut out);
    out.pop().unwrap()
}

fn location(store: &SharedChunkStore, k: ChunkKey) -> Holder {
    let slot = store.arena().locate(&k).unwrap();
    Holder {
        proc: store.proc_name().into(),
        offset: slot.offset,
        len: slot.len,
        generation: slot.generation,
        arena_epoch: store.arena_epoch(),
    }
}

#[test]
fn chunk_published_on_one_worker_is_fetched_without_polluting_local_arena() {
    let fa = fabric("shared-cache-holder");
    let fb = fabric("shared-cache-requester");
    let a = store(&fa, "a");
    let b = store(&fb, "b");

    let published = entry(7, 300);
    a.put(&[(key(1), Arc::new(entry(7, 300)))]);
    let report = a.drain_report();
    assert!(matches!(report.mutations.as_slice(),[ChunkMutation::Publish(k,_)] if *k==key(1)));
    b.apply_peers(&[a.peer_info()]);
    b.apply_delta(true, vec![(key(1), location(&a, key(1)))], &[]);

    let got = lookup(&b, key(1)).expect("remote chunk");
    assert_eq!(&*got.ids, &*published.ids);
    assert_eq!(&*got.media, &*published.media);
    assert_eq!(got.bytes, published.bytes);
    assert_eq!(got.class, published.class);
    assert_eq!(b.stats().remote_hits, 1);
    // Remote fetches do not pollute the requester's authoritative arena.
    assert!(b.arena().locate(&key(1)).is_none());
    assert_eq!(b.arena().stats().entries, 0);
    let report = b.drain_report();
    assert!(report.mutations.is_empty());
    assert_eq!(report.touch, vec![key(1)]);

    // Second lookup fetches remotely again and reuses the pre-registered staging buffer.
    let got2 = lookup(&b, key(1)).expect("second remote chunk");
    assert_eq!(&*got2.ids, &*published.ids);
    let stats = b.stats();
    assert_eq!(stats.remote_hits, 2);
    assert_eq!(stats.staging_pool_allocs, 1);
    assert_eq!(stats.staging_pool_reuses, 1);
    assert_eq!(stats.staging_pool_fallbacks, 0);
    assert_eq!(b.arena().stats().entries, 0);
}

#[test]
fn multi_peer_concurrent_gather_fetches_from_all_peers_and_reuses_staging() {
    let fa = fabric("shared-cache-multi-a");
    let fb = fabric("shared-cache-multi-b");
    let fc = fabric("shared-cache-multi-c");
    let fr = fabric("shared-cache-multi-req");
    let a = store(&fa, "a");
    let b = store(&fb, "b");
    let c = store(&fc, "c");
    let req = store(&fr, "req");

    let e1 = entry(1, 200);
    let e2 = entry(2, 220);
    let e3 = entry(3, 240);
    let e4 = entry(4, 260);
    a.put(&[
        (key(1), Arc::new(e1.clone())),
        (key(4), Arc::new(e4.clone())),
    ]);
    b.put(&[(key(2), Arc::new(e2.clone()))]);
    c.put(&[(key(3), Arc::new(e3.clone()))]);

    let adds = vec![
        (key(1), location(&a, key(1))),
        (key(2), location(&b, key(2))),
        (key(3), location(&c, key(3))),
        (key(4), location(&a, key(4))),
    ];
    req.apply_peers(&[a.peer_info(), b.peer_info(), c.peer_info()]);
    req.apply_delta(true, adds, &[]);

    // Fetch chunks across all 3 peers (plus a duplicate key and a local miss) in one batch.
    let mut out = Vec::new();
    req.get(&[key(1), key(2), key(3), key(1), key(99), key(4)], &mut out);
    assert_eq!(out.len(), 6);
    assert_eq!(&*out[0].as_ref().unwrap().ids, &*e1.ids);
    assert_eq!(&*out[1].as_ref().unwrap().ids, &*e2.ids);
    assert_eq!(&*out[2].as_ref().unwrap().ids, &*e3.ids);
    assert_eq!(&*out[3].as_ref().unwrap().ids, &*e1.ids);
    assert!(out[4].is_none());
    assert_eq!(&*out[5].as_ref().unwrap().ids, &*e4.ids);
    assert_eq!(req.arena().stats().entries, 0);

    let first_stats = req.stats();
    assert_eq!(first_stats.staging_pool_allocs, 3);
    assert_eq!(first_stats.staging_pool_reuses, 0);

    // Repeat the same multi-peer gather: all 3 staging buffers come from the pool with 0 new allocs.
    out.clear();
    req.get(&[key(1), key(2), key(3)], &mut out);
    assert!(out.iter().all(Option::is_some));
    let second_stats = req.stats();
    assert_eq!(second_stats.staging_pool_allocs, 3);
    assert_eq!(second_stats.staging_pool_reuses, 3);
    assert_eq!(second_stats.staging_pool_fallbacks, 0);
}

#[test]
fn small_chunks_skip_remote_gather() {
    let fa = fabric("shared-cache-small-holder");
    let fb = fabric("shared-cache-small-req");
    let a = store(&fa, "a");
    let b = store(&fb, "b").with_min_remote_gather_bytes(512);

    // 20 ids + 2 media = 88 payload bytes (< 512).
    let small = entry(11, 20);
    // 200 ids + 2 media = 808 payload bytes (>= 512).
    let large = entry(22, 200);
    a.put(&[(key(1), Arc::new(small)), (key(2), Arc::new(large.clone()))]);
    let adds = vec![
        (key(1), location(&a, key(1))),
        (key(2), location(&a, key(2))),
    ];
    b.apply_peers(&[a.peer_info()]);
    b.apply_delta(true, adds, &[]);

    assert!(lookup(&b, key(1)).is_none());
    assert_eq!(b.stats().remote_skipped_small, 1);
    assert_eq!(b.stats().remote_hits, 0);
    assert_eq!(b.stats().remote_misses, 0);
    assert!(b.drain_report().miss.is_empty());

    let got = lookup(&b, key(2)).expect("large chunk should fetch remotely");
    assert_eq!(&*got.ids, &*large.ids);
    assert_eq!(b.stats().remote_hits, 1);
}

#[test]
fn slot_holding_another_chunk_is_reported_as_miss() {
    let fa = fabric("shared-cache-stale-holder");
    let fb = fabric("shared-cache-stale-requester");
    let a = store(&fa, "a");
    let b = store(&fb, "b");

    a.put(&[(key(2), Arc::new(entry(9, 200)))]);
    let stale = location(&a, key(2));
    b.apply_peers(&[a.peer_info()]);
    b.apply_delta(true, vec![(key(1), stale.clone())], &[]);
    assert!(lookup(&b, key(1)).is_none());
    let report = b.drain_report();
    assert_eq!(report.miss, vec![(key(1), stale)]);
    assert_eq!(b.stats().remote_misses, 1);
    assert_eq!(b.stats().mirror_entries, 0);
}

#[test]
fn unknown_holder_falls_back_without_network() {
    let fb = fabric("shared-cache-unknown-requester");
    let b = store(&fb, "b");
    b.apply_delta(
        true,
        vec![(
            key(3),
            Holder {
                proc: "ghost".into(),
                generation: 1,
                arena_epoch: 1,
                offset: 0,
                len: (HEADER_BYTES + 600) as u32,
            },
        )],
        &[],
    );
    assert!(lookup(&b, key(3)).is_none());
    assert!(b.drain_report().miss.is_empty());
    assert_eq!(b.stats().remote_unavailable, 1);
}

#[test]
fn removal_delta_preserves_valid_local_copies() {
    let fb = fabric("shared-cache-removal");
    let b = store(&fb, "b");
    b.put(&[(key(4), Arc::new(entry(1, 8)))]);
    assert!(lookup(&b, key(4)).is_some());
    b.apply_delta(false, vec![], &[key(4)]);
    assert!(lookup(&b, key(4)).is_some());
}

#[test]
fn high_watermark_spills_to_max_free_peer_and_accept_spill_publishes() {
    let fa = fabric("shared-cache-spill-src");
    let fb = fabric("shared-cache-spill-dst-b");
    let fc = fabric("shared-cache-spill-dst-c");
    // Four 4 KiB slabs = 16 KiB total; high watermark 50% (8 KiB -> 2 slots).
    let a = SharedChunkStore::new(
        fa.clone(),
        "a".into(),
        format!("loopback:{}", fa.name()),
        4096 * 4,
        Duration::from_secs(5),
    )
    .unwrap()
    .with_high_watermark(0.5);
    let b = store(&fb, "b");
    let c = store(&fc, "c");

    // First two 4 KiB chunks land locally and reach 50% utilization.
    a.put(&[
        (key(1), Arc::new(entry(1, 10))),
        (key(2), Arc::new(entry(2, 10))),
    ]);
    assert_eq!(a.drain_report().mutations.len(), 2);
    assert!(a.arena().is_above_high_watermark());
    assert!(a.drain_spills().is_empty());

    // Advertise peer free capacities: c has 10 KiB, b has 8 KiB.
    a.apply_peers(&[b.peer_info(), c.peer_info()]);
    a.update_peer_free_bytes(&[("b".into(), 8192), ("c".into(), 10_240)]);

    // Next chunk (4 KiB slot) spills to c (10_240 -> 6_144); the following spills to b (8_192 -> 4_096).
    let spill1 = entry(3, 10);
    let spill2 = entry(4, 10);
    a.put(&[
        (key(3), Arc::new(spill1.clone())),
        (key(4), Arc::new(spill2.clone())),
    ]);
    let spills = a.drain_spills();
    assert_eq!(spills.len(), 2);
    assert_eq!(spills[0].target_proc, "c");
    assert_eq!(spills[0].key, key(3));
    assert_eq!(spills[1].target_proc, "b");
    assert_eq!(spills[1].key, key(4));
    assert!(a.arena().locate(&key(3)).is_none());
    assert!(a.arena().locate(&key(4)).is_none());

    // Target peer accepts the spill into its arena and queues publication.
    assert!(c.accept_spill(spills[0].key, &spills[0].entry));
    let c_report = c.drain_report();
    assert_eq!(c_report.mutations.len(), 1);
    assert!(matches!(c_report.mutations[0],ChunkMutation::Publish(k,_) if k==key(3)));
    assert_eq!(c_report.free_bytes, c.free_bytes());
    assert_eq!(&*c.arena().get_entry(&key(3)).unwrap().ids, &*spill1.ids);

    // Duplicate spill (already resident locally) is ignored.
    assert!(!c.accept_spill(spills[0].key, &spills[0].entry));

    // Spill for a key already tracked in the mirror is also ignored.
    b.apply_delta(
        false,
        vec![(
            key(4),
            Holder {
                proc: "c".into(),
                generation: 1,
                arena_epoch: 1,
                offset: 0,
                len: 128,
            },
        )],
        &[],
    );
    assert!(!b.accept_spill(spills[1].key, &spills[1].entry));
}

#[test]
fn accept_spill_rejects_above_high_watermark_and_oversized_entries() {
    let f = fabric("shared-cache-spill-guard");
    // Four 4 KiB slabs -> slab_bytes = 4 KiB, high watermark = 50% (2 slots).
    let s = SharedChunkStore::new(
        f.clone(),
        "s".into(),
        format!("loopback:{}", f.name()),
        4096 * 4,
        Duration::from_secs(5),
    )
    .unwrap()
    .with_high_watermark(0.5);

    // Entry exceeding 4 KiB slab size is rejected even below high watermark.
    let huge = entry(99, 2000);
    assert!(!s.accept_spill(key(50), &huge));
    assert!(s.drain_report().mutations.is_empty());

    // Reach high watermark (2 of 4 slots occupied).
    s.put(&[
        (key(1), Arc::new(entry(1, 10))),
        (key(2), Arc::new(entry(2, 10))),
    ]);
    let _ = s.drain_report();
    assert!(s.arena().is_above_high_watermark());

    // Spills are rejected once the target store is already at or above its high watermark.
    assert!(!s.accept_spill(key(3), &entry(3, 10)));
    assert!(s.arena().locate(&key(3)).is_none());
    assert!(s.drain_report().mutations.is_empty());
}

#[test]
fn remove_peer_prevents_fetches_and_spills_to_offline_peer() {
    let fa = fabric("shared-cache-offline-a");
    let fb = fabric("shared-cache-offline-b");
    let a = store(&fa, "a");
    let b = store(&fb, "b");

    a.put(&[(key(1), Arc::new(entry(5, 300)))]);
    let k = key(1);
    b.apply_peers(&[a.peer_info()]);
    b.update_peer_free_bytes(&[("a".into(), 1 << 20)]);
    b.apply_delta(true, vec![(k, location(&a, k))], &[]);
    assert!(lookup(&b, k).is_some());
    b.remove_peer("a");
    // After peer removal, lookups fall back to miss instead of reusing stale link.
    assert!(lookup(&b, k).is_none());
    assert!(b.drain_report().miss.is_empty());
}

#[test]
fn stale_remote_completion_preserves_new_location_at_same_peer() {
    let fa = fabric("shared-cache-republish-a");
    let fb = fabric("shared-cache-republish-b");
    let a = store(&fa, "a");
    let b = store(&fb, "b");
    a.put(&[
        (key(2), Arc::new(entry(9, 200))),
        (key(1), Arc::new(entry(5, 200))),
    ]);
    let holder = |i| location(&a, if i == 0 { key(2) } else { key(1) });
    b.apply_peers(&[a.peer_info()]);
    b.apply_delta(true, vec![(key(1), holder(0))], &[]);
    let (_, pending) = b.begin_lookup(&[key(1)]);
    b.apply_delta(false, vec![(key(1), holder(1))], &[]);
    assert!(pending.unwrap().finish()[0].1.is_none());
    assert!(b.drain_report().miss.is_empty());
    assert_eq!(lookup(&b, key(1)).unwrap().ids, entry(5, 200).ids);
}

#[test]
fn a_republished_location_supersedes_a_queued_miss() {
    let fb = fabric("shared-cache-queued-miss");
    let b = store(&fb, "b");
    let holder = Holder {
        proc: "a".into(),
        generation: 1,
        arena_epoch: 1,
        offset: 0,
        len: 0,
    };
    b.apply_delta(true, vec![(key(1), holder.clone())], &[]);
    assert!(lookup(&b, key(1)).is_none());
    assert_eq!(b.stats().remote_invalid, 1);
    b.apply_delta(
        false,
        vec![(
            key(1),
            Holder {
                generation: 2,
                len: 128,
                ..holder
            },
        )],
        &[],
    );
    assert!(b.drain_report().miss.is_empty());
}

#[test]
fn recoverable_inventory_preserves_mutation_order_under_concurrent_changes() {
    let f = fabric("shared-inventory-journal");
    let a = store(&f, "a").with_limits(RemoteCacheLimits {
        max_pending_report_bytes: 2 * size_of::<ChunkMutation>(),
        ..Default::default()
    });
    for i in 1..=3 {
        a.put(&[(key(i), Arc::new(entry(i as u32, 42)))]);
    }
    assert_eq!(a.pending_count(), 2);
    assert!(a.drain_report_batch(1).overflow);
    assert!(a.drain_report().overflow);
    assert_eq!(a.stats().journal_overflows, 1);
    a.begin_inventory();
    let first = a.inventory_page(None, 1);
    let (k, slot) = first[0];
    assert_eq!(k, key(1));
    assert_eq!(a.arena().touch(&k), Some(slot));
    assert!(a.evict_if_current(k, slot.generation));
    a.put(&[(k, Arc::new(entry(1, 42)))]);
    let replacement = a.arena().locate(&k).unwrap();
    assert_ne!(replacement.generation, slot.generation);
    assert!(!a.evict_if_current(k, slot.generation));
    assert!(a.read_resident(k, slot.generation).is_none());
    let rest = a.inventory_page(Some(k), 10);
    assert_eq!(
        rest.iter().map(|(k, _)| *k).collect::<Vec<_>>(),
        [key(2), key(3)]
    );
    let first = a.drain_report_batch(1);
    assert!(first.has_more && !first.overflow);
    assert_eq!(first.mutations, [ChunkMutation::Evict(k, slot)]);
    let second = a.drain_report_batch(1);
    assert!(!second.has_more && !second.overflow);
    assert_eq!(second.mutations, [ChunkMutation::Publish(k, replacement)]);
}

#[test]
fn cordon_freezes_writes_but_supports_transfer_and_selective_retirement() {
    let a = store(&fabric("shared-migrate-a"), "a");
    let b = store(&fabric("shared-migrate-b"), "b");
    let k = key(1);
    a.put(&[(k, Arc::new(entry(1, 300)))]);
    let h = location(&a, k);
    b.apply_delta(true, vec![(k, h.clone())], &[]);
    a.set_writable(false);
    assert!(!a.capacity().accepting_spill);
    a.put(&[(key(2), Arc::new(entry(2, 300)))]);
    assert!(a.arena().locate(&key(2)).is_none());
    let chunk = a.read_resident(k, h.generation).unwrap();
    assert!(a.accept_migration(k, &chunk).is_none());
    assert!(!a.accept_spill(key(9), &chunk));
    let dst = b.accept_migration(k, &chunk).unwrap();
    assert_eq!(Some(dst), b.accept_migration(k, &chunk));
    assert_eq!(b.read_resident(k, dst.generation).unwrap().ids, chunk.ids);
    assert!(a.evict_if_current(k, h.generation));
    assert!(a.arena().locate(&k).is_none());
    a.set_writable(true);
    a.put(&[(k, Arc::new(chunk))]);
    assert!(!a.evict_if_current(k, h.generation));
    assert!(a.arena().locate(&k).is_some());
}

#[test]
fn capacity_and_concurrency_limits_do_not_invalidate_remote_entries() {
    let a = store(&fabric("shared-limits-a"), "a");
    let b = store(&fabric("shared-limits-b"), "b")
        .with_staging_pool(1, 2048)
        .with_limits(RemoteCacheLimits {
            max_staging_bytes: 2048,
            max_inflight_bytes: 2048,
            max_peer_inflight_bytes: 2048,
            max_gather_chunks: 1,
            ..Default::default()
        });
    for i in 1..=2 {
        a.put(&[(key(i), Arc::new(entry(i as u32, 300)))]);
    }
    b.apply_peers(&[a.peer_info()]);
    b.apply_delta(
        true,
        (1..=2).map(|i| (key(i), location(&a, key(i)))).collect(),
        &[],
    );
    let (items, pending) = b.begin_lookup(&[key(1), key(2)]);
    assert!(matches!(
        items.as_slice(),
        [
            keel_tokenize::LookupItem::Pending,
            keel_tokenize::LookupItem::Miss
        ]
    ));
    assert_eq!(b.stats().staging_inflight_bytes, 2048);
    assert_eq!(b.stats().remote_exhausted, 1);
    assert!(lookup(&b, key(2)).is_none());
    assert!(b.drain_report().miss.is_empty());
    assert_eq!(b.stats().mirror_entries, 2);
    assert_eq!(
        pending.unwrap().finish()[0].1.as_ref().unwrap().ids,
        entry(1, 300).ids
    );
    assert_eq!(b.stats().staging_inflight_bytes, 0);
    assert_eq!(lookup(&b, key(2)).unwrap().ids, entry(2, 300).ids);
    assert_eq!(b.stats().staging_bytes, 2048);
    assert_eq!(b.stats().remote_reused_tokens, 600);
    b.set_remote_enabled(false);
    assert!(lookup(&b, key(1)).is_none());
    assert_eq!(b.stats().remote_hits, 2);
}

#[test]
fn restarted_worker_cannot_read_or_delete_locations_from_other_arenas() {
    let a = store(&fabric("shared-restart-a"), "a");
    let c = store(&fabric("shared-restart-c"), "c");
    let b = store(&fabric("shared-restart-b"), "b");
    a.put(&[(key(1), Arc::new(entry(1, 300)))]);
    c.put(&[(key(1), Arc::new(entry(1, 300)))]);
    b.apply_peers(&[a.peer_info(), c.peer_info()]);
    let mut adds = Vec::new();
    for n in 0u128..1000 {
        adds.push((n.to_le_bytes(), location(&a, key(1))));
    }
    b.apply_delta(true, adds, &[]);
    b.apply_delta(false, vec![(key(1), location(&c, key(1)))], &[]);
    b.remove_peer("a");
    assert_eq!(b.stats().mirror_entries, 1);
    assert_eq!(b.holder(&key(1)), Some(location(&c, key(1))));
    assert!(lookup(&b, key(1)).is_some());
    let restarted = store(&fabric("shared-restart-new"), "a");
    b.apply_peers(&[restarted.peer_info()]);
    b.apply_delta(false, vec![(key(2), location(&a, key(1)))], &[]);
    assert!(lookup(&b, key(2)).is_none());
    assert!(b.drain_report().miss.is_empty());
    b.replace_peers(&[restarted.peer_info()]);
    assert!(b.holder(&key(1)).is_none());
}

#[test]
fn bounded_spills_release_their_reservations_only_for_the_same_epoch() {
    let f = fabric("shared-spill-budget");
    let a = SharedChunkStore::new(
        f.clone(),
        "a".into(),
        format!("loopback:{}", f.name()),
        4096 * 4,
        Duration::from_secs(1),
    )
    .unwrap()
    .with_high_watermark(0.5)
    .with_limits(RemoteCacheLimits {
        max_spill_bytes: 4096,
        ..Default::default()
    });
    let b = store(&fabric("shared-spill-peer"), "b");
    a.apply_peers(&[b.peer_info()]);
    a.update_peer_capacity("b", b.arena_epoch(), b.capacity());
    for i in 1..=4 {
        a.put(&[(key(i), Arc::new(entry(i as u32, 120)))]);
    }
    let pending = a.drain_spill_batch(1);
    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0].target_epoch, b.arena_epoch());
    assert_eq!(a.stats().spills_dropped, 1);
    a.finish_spill("b", b.arena_epoch().wrapping_add(1), 4096);
    assert_eq!(a.stats().spill_pending_bytes, 4096);
    a.finish_spill("b", b.arena_epoch(), pending[0].reserved_bytes);
    assert_eq!(a.stats().spill_pending_bytes, 0);
}

#[test]
fn unix_peer_reads_guarded_host_slot_and_rejects_stale_generation() {
    use keel_transport::ControlConfig;
    use std::time::Instant;
    let path = std::env::temp_dir().join(format!("keel-tokenize-{}.sock", std::process::id()));
    let fa = Fabric::new(FabricConfig {
        name: "shared-unix-holder".into(),
        control: Some(ControlConfig {
            unix: Some(path.clone()),
            ..Default::default()
        }),
        ..Default::default()
    })
    .unwrap();
    let a = SharedChunkStore::new(
        fa,
        "a".into(),
        format!("unix:{}", path.display()),
        2 << 20,
        Duration::from_secs(1),
    )
    .unwrap();
    let b = store(&fabric("shared-unix-reader"), "b");
    a.put(&[(key(1), Arc::new(entry(1, 300)))]);
    let h = location(&a, key(1));
    b.apply_peers(&[a.peer_info()]);
    let deadline = Instant::now() + Duration::from_secs(5);
    while !b.peer_ready("a") {
        assert!(Instant::now() < deadline, "background connection failed");
        std::thread::sleep(Duration::from_millis(5));
    }
    b.apply_delta(true, vec![(key(1), h.clone())], &[]);
    assert_eq!(lookup(&b, key(1)).unwrap().ids, entry(1, 300).ids);
    let wrong = Holder {
        generation: h.generation + 1,
        ..h
    };
    b.apply_delta(false, vec![(key(1), wrong.clone())], &[]);
    assert!(lookup(&b, key(1)).is_none());
    assert_eq!(b.drain_report().miss, vec![(key(1), wrong)]);
    assert_eq!(b.stats().staging_bytes, 0);
    assert!(b.peer_ready("a"));
    assert_eq!(b.stats().remote_transport_errors, 0);
    b.apply_delta(false, vec![(key(1), location(&a, key(1)))], &[]);
    assert_eq!(lookup(&b, key(1)).unwrap().ids, entry(1, 300).ids);
    drop(a);
    let _ = std::fs::remove_file(path);
}

#[test]
fn migration_reservation_excludes_target_until_last_ack_or_rollback() {
    let f = fabric("shared-evict-target");
    let a = SharedChunkStore::new(
        f.clone(),
        "a".into(),
        format!("loopback:{}", f.name()),
        4096,
        Duration::from_secs(1),
    )
    .unwrap();
    let e = entry(1, 10);
    let k = key(1);
    let (slot, hold1) = a.accept_migration_held(k, &e).unwrap();
    let (same, hold2) = a.accept_migration_held(k, &e).unwrap();
    assert_eq!(slot, same);
    let waiting = hold2.clone();
    drop(hold2);
    drop(hold1);
    assert_eq!(a.capacity().free_slots[0], 0);
    for _ in 0..10 {
        assert!(a.accept_migration_held(key(2), &e).is_none());
        a.put(&[(key(3), Arc::new(e.clone()))]);
        assert!(!a.evict_if_current(k, slot.generation));
        assert_eq!(lookup(&a, k).unwrap().ids, e.ids);
        assert_eq!(a.arena().locate(&k), Some(slot));
    }
    drop(waiting);
    assert!(a.evict_if_current(k, slot.generation));
    assert_eq!(a.pending_count(), 2);
    assert_eq!(a.capacity().quarantined_bytes, 4096);
}

#[test]
fn failed_peer_registration_isolated_from_stale_and_local_hits() {
    let a = store(&fabric("shared-gone-a"), "a");
    let b = store(&fabric("shared-gone-b"), "b");
    a.put(&[(key(1), Arc::new(entry(1, 300)))]);
    b.put(&[(key(2), Arc::new(entry(2, 300)))]);
    b.apply_peers(&[a.peer_info()]);
    b.apply_delta(true, vec![(key(1), location(&a, key(1)))], &[]);
    drop(a);
    let mut out = Vec::new();
    b.get(&[key(1), key(2)], &mut out);
    assert!(out[0].is_none());
    assert_eq!(out[1].as_ref().unwrap().ids, entry(2, 300).ids);
    assert!(b.drain_report().miss.is_empty());
    assert!(b.holder(&key(1)).is_some());
    assert_eq!(b.stats().staging_inflight_bytes, 0);
    assert_eq!(b.stats().staging_bytes, 0);
}

#[test]
fn mixed_gather_only_invalidates_rejected_generations() {
    let a = store(&fabric("shared-mixed-a"), "a");
    let b = store(&fabric("shared-mixed-b"), "b");
    a.put(&[
        (key(1), Arc::new(entry(1, 300))),
        (key(2), Arc::new(entry(2, 300))),
    ]);
    b.apply_peers(&[a.peer_info()]);
    let mut wrong = location(&a, key(1));
    wrong.generation += 1;
    b.apply_delta(
        true,
        vec![(key(1), wrong.clone()), (key(2), location(&a, key(2)))],
        &[],
    );
    let mut out = Vec::new();
    b.get(&[key(1), key(2)], &mut out);
    assert!(out[0].is_none());
    assert_eq!(out[1].as_ref().unwrap().ids, entry(2, 300).ids);
    assert_eq!(b.drain_report().miss, vec![(key(1), wrong)]);
    assert!(b.peer_ready("a"));
    assert_eq!(b.stats().remote_invalid, 1);
    assert_eq!(b.stats().remote_hits, 1);
}

#[test]
fn incoming_media_may_repeat_or_target_end_but_must_be_in_range() {
    let a = store(&fabric("shared-media"), "a");
    let mut e = entry(1, 2);
    e.media = vec![1, 0].into();
    assert!(!a.accept_spill(key(1), &e));
    e.media = vec![0, 3].into();
    assert!(a.accept_migration_held(key(1), &e).is_none());
    e.media = vec![2, 2].into();
    assert!(a.accept_spill(key(1), &e));
    e.ids = Arc::from([]);
    e.media = vec![0, 0].into();
    assert!(a.accept_migration_held(key(2), &e).is_some());
}

#[test]
fn stalled_peer_handshake_does_not_delay_a_healthy_peer_or_query() {
    use keel_transport::ControlConfig;
    use std::{os::unix::net::UnixListener, time::Instant};
    let dir = std::env::temp_dir();
    let slow = dir.join(format!("keel-slow-{}.sock", std::process::id()));
    let path = dir.join(format!("keel-other-{}.sock", std::process::id()));
    let held = UnixListener::bind(&slow).unwrap();
    held.set_nonblocking(true).unwrap();
    let fa = Fabric::new(FabricConfig {
        name: "shared-ready".into(),
        control: Some(ControlConfig {
            unix: Some(path.clone()),
            ..Default::default()
        }),
        ..Default::default()
    })
    .unwrap();
    let a = SharedChunkStore::new(
        fa,
        "a".into(),
        format!("unix:{}", path.display()),
        1 << 20,
        Duration::from_secs(1),
    )
    .unwrap();
    let b = store(&fabric("shared-dial-reader"), "b");
    a.put(&[(key(1), Arc::new(entry(1, 300)))]);
    let mut peer = a.peer_info();
    peer.proc = "slow".into();
    peer.fabric_addr = format!("unix:{}", slow.display());
    let deadline = Instant::now() + Duration::from_secs(3);
    b.apply_peers(&[peer]);
    let socket = loop {
        match held.accept() {
            Ok((socket, _)) => break socket,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                assert!(Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => panic!("{e}"),
        }
    };
    b.apply_peers(&[a.peer_info()]);
    let mut other = location(&a, key(1));
    other.proc = "slow".into();
    b.apply_delta(
        true,
        vec![(key(1), location(&a, key(1))), (key(2), other)],
        &[],
    );
    while !b.peer_ready("a") {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(5));
    }
    let mut out = Vec::new();
    b.get(&[key(2), key(1)], &mut out);
    assert!(out[0].is_none());
    assert_eq!(out[1].as_ref().unwrap().ids, entry(1, 300).ids);
    assert_eq!(b.stats().remote_unavailable, 1);
    assert!(b.drain_report().miss.is_empty());
    drop(socket);
    drop(held);
    let _ = std::fs::remove_file(slow);
}

#[test]
fn timed_out_remote_read_keeps_staging_charged_until_actual_completion() {
    use keel_transport::ControlConfig;
    use std::{
        sync::{Mutex, mpsc},
        time::Instant,
    };
    let path = std::env::temp_dir().join(format!("keel-held-{}.sock", std::process::id()));
    let fa = Fabric::new(FabricConfig {
        name: "shared-held".into(),
        control: Some(ControlConfig {
            unix: Some(path.clone()),
            ..Default::default()
        }),
        ..Default::default()
    })
    .unwrap();
    let arena = keel_tokenize::ArenaStore::new_default(&fa, 1 << 20).unwrap();
    let slot = arena.put_entry(key(1), &entry(1, 300)).unwrap();
    let (began_tx, began_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let release_rx = Mutex::new(release_rx);
    // Inject delay at the serving boundary while a real Unix request is outstanding.
    let desc = fa
        .export_guarded(arena.region(), move |_, _, _, _| {
            began_tx.send(()).ok()?;
            release_rx
                .lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(5))
                .ok()?;
            Some(Arc::new(()))
        })
        .unwrap();
    let b = SharedChunkStore::new(
        fabric("shared-stall-reader"),
        "b".into(),
        "loopback:shared-stall-reader".into(),
        1 << 20,
        Duration::from_millis(300),
    )
    .unwrap()
    .with_staging_pool(1, 4096)
    .with_limits(RemoteCacheLimits {
        max_staging_bytes: 4096,
        ..Default::default()
    });
    b.apply_peers(&[keel_tokenize::PeerInfo {
        proc: "a".into(),
        arena_epoch: 42,
        fabric_addr: format!("unix:{}", path.display()),
        arena: desc.to_bytes(),
    }]);
    let deadline = Instant::now() + Duration::from_secs(3);
    while !b.peer_ready("a") {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(5));
    }
    b.apply_delta(
        true,
        vec![(
            key(1),
            Holder {
                proc: "a".into(),
                arena_epoch: 42,
                generation: slot.generation,
                offset: slot.offset,
                len: slot.len,
            },
        )],
        &[],
    );
    let (_, pending) = b.begin_lookup(&[key(1)]);
    began_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(pending.unwrap().finish()[0].1.is_none());
    assert_eq!(b.stats().remote_timeouts, 1);
    assert_eq!(b.stats().staging_retired_bytes, 4096);
    assert!(lookup(&b, key(1)).is_none());
    assert_eq!(b.stats().remote_exhausted, 1);
    assert!(b.drain_report().miss.is_empty());
    release_tx.send(()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(3);
    while b.stats().staging_inflight_bytes != 0 {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(b.stats().staging_retired_bytes, 0);
}
