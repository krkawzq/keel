use super::*;
use crate::ChunkClass;
use keel_transport::FabricConfig;

fn test_fabric(name: &str) -> Arc<Fabric> {
    Fabric::new(FabricConfig {
        name: name.into(),
        ..FabricConfig::default()
    })
    .unwrap()
}

fn test_key(n: u8) -> ChunkKey {
    let mut k = [0u8; 16];
    k[0] = n;
    k
}

fn test_entry(seed: u32, ids: usize) -> ChunkEntry {
    ChunkEntry {
        ids: (0..ids as u32).map(|i| i ^ seed).collect::<Vec<_>>().into(),
        media: vec![seed].into(),
        class: ChunkClass::Shared,
        bytes: ids * 3,
    }
}

#[test]
fn quarantine_is_at_least_twice_fetch_timeout() {
    let f = test_fabric("shared-quarantine-scale");
    let short = SharedChunkStore::new(
        f.clone(),
        "short".into(),
        format!("loopback:{}", f.name()),
        4096 * 4,
        Duration::from_millis(200),
    )
    .unwrap();
    assert_eq!(short.arena().quarantine(), DEFAULT_QUARANTINE);

    let long = SharedChunkStore::new(
        f.clone(),
        "long".into(),
        format!("loopback:{}", f.name()),
        4096 * 4,
        Duration::from_secs(5),
    )
    .unwrap();
    assert_eq!(long.arena().quarantine(), Duration::from_secs(10));
}

#[test]
fn dropped_pending_lookups_reuse_single_reaper_and_return_staging() {
    let fa = test_fabric("shared-reaper-holder");
    let fb = test_fabric("shared-reaper-req");
    let a = SharedChunkStore::new(
        fa.clone(),
        "a".into(),
        format!("loopback:{}", fa.name()),
        8 << 20,
        Duration::from_secs(5),
    )
    .unwrap();
    let b = SharedChunkStore::new(
        fb.clone(),
        "b".into(),
        format!("loopback:{}", fb.name()),
        8 << 20,
        Duration::from_secs(5),
    )
    .unwrap()
    .with_staging_pool(2, 1 << 20);

    a.put(&[(test_key(1), Arc::new(test_entry(1, 300)))]);
    let ChunkMutation::Publish(
        k,
        SlotRef {
            offset,
            len,
            generation,
        },
    ) = a.drain_report().mutations[0]
    else {
        panic!()
    };
    b.apply_peers(&[a.peer_info()]);
    b.apply_delta(
        true,
        vec![(
            k,
            Holder {
                proc: "a".into(),
                offset,
                len,
                generation,
                arena_epoch: a.arena_epoch(),
            },
        )],
        &[],
    );

    // Drop many pending lookups without calling finish(); the reaper spawns at most 1 thread.
    for _ in 0..32 {
        let (_, pending) = b.begin_lookup(&[k]);
        drop(pending);
    }
    assert!(b.remote.reaper.spawns.load(Ordering::Relaxed) <= 1);

    // Wait briefly for any asynchronous cancellations to return leases to the pool.
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let free = b.staging.state.lock().free.len();
        let created = b.staging.state.lock().created;
        if free == created && b.stats().staging_inflight_bytes == 0 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "staging leases were not reclaimed"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(b.remote.reaper.spawns.load(Ordering::Relaxed) <= 1);
}

#[test]
fn expired_budget_skips_submission_without_invalidating_connection() {
    let fa = test_fabric("shared-timeout-holder");
    let fb = test_fabric("shared-timeout-req");
    let a = SharedChunkStore::new(
        fa.clone(),
        "a".into(),
        format!("loopback:{}", fa.name()),
        8 << 20,
        Duration::from_secs(5),
    )
    .unwrap();
    let b = SharedChunkStore::new(
        fb.clone(),
        "b".into(),
        format!("loopback:{}", fb.name()),
        8 << 20,
        Duration::ZERO,
    )
    .unwrap();

    a.put(&[(test_key(1), Arc::new(test_entry(1, 300)))]);
    let ChunkMutation::Publish(
        k,
        SlotRef {
            offset,
            len,
            generation,
        },
    ) = a.drain_report().mutations[0]
    else {
        panic!()
    };
    b.apply_peers(&[a.peer_info()]);
    b.apply_delta(
        true,
        vec![(
            k,
            Holder {
                proc: "a".into(),
                offset,
                len,
                generation,
                arena_epoch: a.arena_epoch(),
            },
        )],
        &[],
    );

    let (items, pending) = b.begin_lookup(&[k]);
    assert!(pending.is_none());
    assert!(matches!(items.as_slice(), [LookupItem::Miss]));
    assert!(b.peer_ready("a"));
    assert_eq!(b.stats().remote_timeouts, 1);
    assert_eq!(b.stats().staging_bytes, 0);
    assert!(b.drain_report().miss.is_empty());
    assert!(b.holder(&k).is_some());
}

#[test]
fn remove_peer_clears_peer_link_free_bytes_and_spills() {
    let fa = test_fabric("shared-rm-a");
    let fb = test_fabric("shared-rm-b");
    let a = SharedChunkStore::new(
        fa.clone(),
        "a".into(),
        format!("loopback:{}", fa.name()),
        8 << 20,
        Duration::from_secs(5),
    )
    .unwrap();
    let b = SharedChunkStore::new(
        fb.clone(),
        "b".into(),
        format!("loopback:{}", fb.name()),
        4096 * 2,
        Duration::from_secs(5),
    )
    .unwrap()
    .with_high_watermark(0.5);

    a.put(&[(test_key(1), Arc::new(test_entry(1, 300)))]);
    let ChunkMutation::Publish(
        k,
        SlotRef {
            offset,
            len,
            generation,
        },
    ) = a.drain_report().mutations[0]
    else {
        panic!()
    };
    b.apply_peers(&[a.peer_info()]);
    b.update_peer_free_bytes(&[("a".into(), 65536)]);
    b.apply_delta(
        true,
        vec![(
            k,
            Holder {
                proc: "a".into(),
                offset,
                len,
                generation,
                arena_epoch: a.arena_epoch(),
            },
        )],
        &[],
    );
    // Trigger a link creation to "a".
    let mut out = Vec::new();
    b.get(&[k], &mut out);
    assert!(out[0].is_some());
    assert!(b.peer_ready("a"));

    // Queue a spill to "a".
    b.put(&[
        (test_key(10), Arc::new(test_entry(10, 10))),
        (test_key(11), Arc::new(test_entry(11, 10))),
    ]);
    assert!(b.stats().spill_pending_bytes > 0);
    let stale_peer = b.peers.read()["a"].clone();
    b.replace_peers(&[]);
    assert!(!b.peer_ready("a"));
    assert!(b.drain_spills().is_empty());
    assert_eq!(b.stats().spill_pending_bytes, 0);
    b.apply_peers(&[a.peer_info()]);
    assert!(!Arc::ptr_eq(&stale_peer, &b.peers.read()["a"]));
    assert!(b.peer_ready("a"));
}

#[test]
fn tcp_peer_without_rdma_data_path_is_marked_unsupported_without_batch_failures() {
    use keel_transport::ControlConfig;

    let fa = Fabric::new(FabricConfig {
        name: "master-no-rdma".into(),
        control: Some(ControlConfig {
            listen: Some("127.0.0.1:0".parse().unwrap()),
            ..Default::default()
        }),
        ..FabricConfig::default()
    })
    .unwrap();
    let fb = Fabric::new(FabricConfig {
        name: "worker-no-rdma".into(),
        control: Some(ControlConfig {
            listen: Some("127.0.0.1:0".parse().unwrap()),
            ..Default::default()
        }),
        ..FabricConfig::default()
    })
    .unwrap();

    // Verify Peer::has_data_path reports false for TCP peers without RDMA rails and true for loopback.
    let tcp_addr = PeerAddr::Tcp(fa.capabilities().control.unwrap());
    let tcp_peer = fb.connect(&tcp_addr).unwrap();
    assert!(!tcp_peer.has_data_path());
    let lb_peer = fb.connect(&PeerAddr::Loopback(fa.name().into())).unwrap();
    assert!(lb_peer.has_data_path());

    let a_addr = fa.capabilities().control.unwrap().to_string();
    let b_addr = fb.capabilities().control.unwrap().to_string();
    let a = SharedChunkStore::new(
        fa.clone(),
        "master".into(),
        a_addr,
        8 << 20,
        Duration::from_secs(2),
    )
    .unwrap();
    let b = SharedChunkStore::new(
        fb.clone(),
        "node-master".into(),
        b_addr,
        8 << 20,
        Duration::from_secs(2),
    )
    .unwrap();

    a.put(&[(test_key(7), Arc::new(test_entry(7, 300)))]);
    let ChunkMutation::Publish(
        k,
        SlotRef {
            offset,
            len,
            generation,
        },
    ) = a.drain_report().mutations[0]
    else {
        panic!("expected publish mutation");
    };

    b.apply_peers(&[a.peer_info()]);
    b.apply_delta(
        true,
        vec![(
            k,
            Holder {
                proc: "master".into(),
                offset,
                len,
                generation,
                arena_epoch: a.arena_epoch(),
            },
        )],
        &[],
    );

    // Wait for the background dialer to probe the TCP peer and classify it as unsupported.
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let mut out = Vec::new();
        b.get(&[k], &mut out);
        assert_eq!(out.len(), 1);
        assert!(out[0].is_none());
        if b.stats().remote_unavailable > 0 && !b.peer_ready("master") {
            // Give the dial thread a brief moment to settle, then probe again.
            std::thread::sleep(Duration::from_millis(20));
            let mut out2 = Vec::new();
            b.get(&[k], &mut out2);
            assert!(out2[0].is_none());
            break;
        }
        assert!(
            Instant::now() < deadline,
            "TCP peer without RDMA did not settle into unsupported state"
        );
        std::thread::sleep(Duration::from_millis(10));
    }

    assert!(!b.peer_ready("master"));
    assert_eq!(
        b.stats().remote_transport_errors,
        0,
        "must skip unsupported TCP peer without submitting failing RemoteCopy batches"
    );
    let batches_failed = |f: &Fabric| -> f64 {
        f.metrics()
            .into_iter()
            .find_map(|(k, v)| (k == "batches.not_ok").then_some(v))
            .unwrap_or(0.0)
    };
    assert_eq!(
        batches_failed(&fa),
        0.0,
        "peer fabric must see zero transport.batch_failed"
    );
    assert_eq!(
        batches_failed(&fb),
        0.0,
        "requester fabric must see zero transport.batch_failed"
    );
}
