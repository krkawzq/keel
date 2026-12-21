//! Host memory: every piece combination, windows, fan-out, inline and fill
//! sources against byte models; NUMA placement; caller memory; slices.

mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use common::*;
use keel_transport::*;

/// A source for `len` bytes: a location of `src` most of the time, else
/// inline bytes or a fill value.
fn random_source(rng: &mut Rng, src: &RegionRef, src_len: u64, len: u64) -> Source {
    match rng.range(0, 9) {
        0 if len <= INLINE_MAX as u64 => {
            let mut b = vec![0u8; len as usize];
            rng.fill(&mut b);
            Source::Inline(b.into())
        }
        1 => Source::Fill {
            byte: rng.range(0, 255) as u8,
            len,
        },
        _ => Source::Loc(random_src(rng, src, src_len, len, 1)),
    }
}

/// Random batches of host transfers: sources of one region (or inline and
/// fill), one to three destinations each in the other regions, spread over
/// one or two operations, checked against models.
#[test]
fn random_host_transfers_match_a_model() {
    let f = fabric("host");
    let size: u64 = 4 << 20;
    let regions = [
        f.alloc_host(size, HostOpts::default()).unwrap(),
        f.alloc_host(
            size,
            HostOpts {
                lock: false,
                ..HostOpts::default()
            },
        )
        .unwrap(),
        f.alloc_host(size, HostOpts::default()).unwrap(),
    ];
    let mut rng = Rng::new(1);
    for r in &regions {
        rng.fill(bytes(r));
    }
    let ids: Vec<u64> = regions.iter().map(Region::id).collect();
    let mut models: Vec<Vec<u8>> = regions.iter().map(|r| bytes(r).to_vec()).collect();
    for round in 0..80u64 {
        let s = (round % 3) as usize;
        let others: Vec<usize> = (0..3).filter(|&i| i != s).collect();
        let src_ref = RegionRef::from(&regions[s]);
        let k = rng.range(1, 5);
        let window = size / k;
        let mut transfers = Vec::new();
        for t in 0..k {
            let len = random_len(&mut rng, window, 1);
            let src = random_source(&mut rng, &src_ref, size, len);
            // Destinations in distinct regions, each in window `t`.
            let n = rng.range(1, 2) as usize;
            let mut dsts = Vec::new();
            for &d in others.iter().take(n) {
                dsts.push(random_dst(
                    &mut rng,
                    &RegionRef::from(&regions[d]),
                    t * window,
                    (t + 1) * window,
                    len,
                    1,
                ));
            }
            transfers.push(Transfer { src, dsts });
        }
        let cut = rng.range(0, transfers.len() as u64) as usize;
        let batch = Batch {
            tag: round,
            ..Batch::new(vec![
                Op::moves(transfers[..cut].to_vec()),
                Op::moves(transfers[cut..].to_vec()),
            ])
        };
        let c = run(&f, batch);
        assert_ok(&c);
        assert_eq!(c.tag, round);
        for t in &transfers {
            apply(&mut models, &ids, t, region_id);
        }
        for (i, r) in regions.iter().enumerate() {
            assert!(
                bytes(r) == models[i].as_slice(),
                "round {round}: region {i}"
            );
        }
    }
}

/// One page list shared by several pieces (a page made of parts that share
/// numbers), moved between a split layout and a packed one and back.
#[test]
fn parts_sharing_one_page_list_move_between_layouts() {
    let f = fabric("parts");
    let mut rng = Rng::new(2);
    let (pages, k_len, v_len) = (64u64, 3072u64, 1024u64);
    // Split: all K parts, then all V parts. Packed: K then V within a page.
    let split = f
        .alloc_host(pages * (k_len + v_len), HostOpts::default())
        .unwrap();
    let packed = f
        .alloc_host(pages * (k_len + v_len), HostOpts::default())
        .unwrap();
    let back = f
        .alloc_host(pages * (k_len + v_len), HostOpts::default())
        .unwrap();
    rng.fill(bytes(&split));
    let mut list: Vec<u32> = (0..pages as u32).collect();
    rng.shuffle(&mut list);
    let ids: Arc<[u32]> = list[..40].to_vec().into();
    let geometry = |r: &Region, parts: [(u64, u64, u64); 2]| {
        Loc::new(
            r,
            parts
                .iter()
                .map(|&(base, stride, len)| Piece::Pages {
                    base,
                    stride,
                    len,
                    ids: Ids::List(ids.clone()),
                })
                .collect::<Vec<_>>(),
        )
    };
    let s = geometry(&split, [(0, k_len, k_len), (pages * k_len, v_len, v_len)]);
    let p = geometry(
        &packed,
        [(0, k_len + v_len, k_len), (k_len, k_len + v_len, v_len)],
    );
    let b = geometry(&back, [(0, k_len, k_len), (pages * k_len, v_len, v_len)]);
    assert_ok(&run(&f, single(s.clone(), p.clone())));
    assert_ok(&run(&f, single(p, b.clone())));
    assert_eq!(gather(bytes(&back), &b), gather(bytes(&split), &s));
    // Packed: page i's K and V parts are adjacent.
    let i = ids[0] as usize;
    let page = (k_len + v_len) as usize;
    assert_eq!(
        &bytes(&packed)[i * page..i * page + k_len as usize],
        &bytes(&split)[i * k_len as usize..(i + 1) * k_len as usize]
    );
}

/// Regions bound to each NUMA node, copied across nodes both ways.
#[test]
fn copies_between_numa_nodes() {
    let f = fabric("numa");
    let nodes: Vec<Option<u16>> = match f.capabilities().numa.as_slice() {
        [] => vec![None],
        caps => caps.iter().map(|n| Some(n.node)).collect(),
    };
    let len = 3 << 20;
    let regions: Vec<Region> = nodes
        .iter()
        .map(|&numa| {
            f.alloc_host(
                len,
                HostOpts {
                    numa,
                    ..HostOpts::default()
                },
            )
            .unwrap()
        })
        .collect();
    for (r, &numa) in regions.iter().zip(&nodes) {
        if numa.is_some() {
            assert_eq!(r.numa(), numa);
        }
    }
    let mut rng = Rng::new(3);
    let tmp = f.alloc_host(len, HostOpts::default()).unwrap();
    for src in &regions {
        for dst in regions.iter().chain([&tmp]).filter(|d| d.id() != src.id()) {
            rng.fill(bytes(src));
            assert_ok(&run(
                &f,
                single(Loc::span(src, 0, len), Loc::span(dst, 0, len)),
            ));
            assert!(bytes(dst) == bytes(src));
        }
    }
}

/// Memory the caller owns, registered with an owner that the region keeps
/// until it and its batches are gone.
#[test]
fn registered_memory_is_kept_by_its_owner() {
    let f = fabric("reg");
    let mut rng = Rng::new(4);
    let mut a = vec![0u8; 1 << 20];
    rng.fill(&mut a);
    let b: Arc<Vec<u8>> = Arc::new(vec![0u8; 1 << 20]);
    let ra = unsafe {
        f.register_host(
            a.as_mut_ptr(),
            a.len() as u64,
            HostOpts {
                lock: false,
                ..HostOpts::default()
            },
            None,
        )
    }
    .unwrap();
    let owner: Owner = b.clone();
    let rb = unsafe {
        f.register_host(
            b.as_ptr() as *mut u8,
            b.len() as u64,
            HostOpts::default(),
            Some(owner),
        )
    }
    .unwrap();
    assert_eq!(Arc::strong_count(&b), 2);
    let pages: Vec<u32> = (0..256).rev().collect();
    assert_ok(&run(
        &f,
        single(
            Loc::pages(&ra, 0, 4096, 4096, pages.clone()),
            Loc::span(&rb, 0, 1 << 20),
        ),
    ));
    let slice = rb.slice(4096, 4096).unwrap();
    drop((ra, rb));
    // The slice still holds the registration and its owner.
    assert_eq!(Arc::strong_count(&b), 2);
    drop(slice);
    // The batch's last references go with the threads that finished it,
    // just after its result is published.
    let until = Instant::now() + Duration::from_secs(5);
    while Arc::strong_count(&b) > 1 && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(Arc::strong_count(&b), 1);
    for (i, &p) in pages.iter().enumerate() {
        assert_eq!(
            &b[i * 4096..(i + 1) * 4096],
            &a[p as usize * 4096..(p as usize + 1) * 4096]
        );
    }
    assert!(matches!(
        unsafe {
            f.register_host(
                a.as_mut_ptr(),
                4096,
                HostOpts {
                    shareable: true,
                    ..HostOpts::default()
                },
                None,
            )
        },
        Err(Error::Invalid(_))
    ));
}

/// A slice addresses its own range: offsets from its start, bounds at its
/// end, overlap seen through the shared registration.
#[test]
fn slices_address_their_own_range() {
    let f = fabric("slice");
    let r = f.alloc_host(1 << 20, HostOpts::default()).unwrap();
    let other = f.alloc_host(1 << 20, HostOpts::default()).unwrap();
    Rng::new(5).fill(bytes(&r));
    let s = r.slice(100_000, 50_000).unwrap();
    assert_eq!((s.len(), s.kind()), (50_000, RegionKind::Host));
    assert_ne!(s.id(), r.id());
    assert_eq!(
        s.host_ptr().unwrap() as usize,
        r.host_ptr().unwrap() as usize + 100_000
    );
    let RegionInfo::Host { addr, len, .. } = s.info() else {
        panic!()
    };
    assert_eq!(
        (addr, len),
        (r.host_ptr().unwrap() as u64 + 100_000, 50_000)
    );
    // A slice of a slice.
    let ss = s.slice(1000, 2000).unwrap();
    assert_ok(&run(
        &f,
        single(Loc::span(&ss, 0, 2000), Loc::span(&other, 0, 2000)),
    ));
    assert!(bytes(&other)[..2000] == bytes(&r)[101_000..103_000]);
    // Bounds are the slice's.
    let c = run(
        &f,
        single(Loc::span(&s, 49_000, 2000), Loc::span(&other, 0, 2000)),
    );
    assert!(matches!(c.failed[0].error, Error::Invalid(_)), "{c:?}");
    assert!(matches!(r.slice(1 << 20, 1), Err(Error::Invalid(_))));
    assert!(matches!(r.slice(u64::MAX, 2), Err(Error::Invalid(_))));
    // Overlap through two handles of one registration.
    let c = run(
        &f,
        single(Loc::span(&r, 100_000, 100), Loc::span(&s, 50, 100)),
    );
    assert!(matches!(c.failed[0].error, Error::Invalid(_)), "{c:?}");
    assert_ok(&run(
        &f,
        single(Loc::span(&r, 0, 100), Loc::span(&s, 0, 100)),
    ));
    assert!(bytes(&r)[100_000..100_100] == bytes(&r)[..100]);
}

#[test]
fn concurrent_opposite_copies_and_small_fills_share_host_storage() {
    let mut cfg = config("shared-copies");
    cfg.staging.chunk_bytes = 8 << 20;
    cfg.staging.host_bytes_per_numa = 16 << 20;
    let f = Fabric::new(cfg).unwrap();
    let size = (9 << 20) + 91;
    let a = f.alloc_host(size, Default::default()).unwrap();
    let b = f.alloc_host(size, Default::default()).unwrap();
    bytes(&a).fill(1);
    bytes(&b).fill(2);
    let mut tickets = Vec::new();
    for (src, dst) in [(&a, &b), (&b, &a), (&a, &b), (&b, &a)] {
        let fill = Transfer::fill(3, Loc::span(dst, (2 << 20) - 21, 64 << 10));
        let copy = Transfer::new(Loc::span(src, 17, size - 17), Loc::span(dst, 17, size - 17));
        tickets.push(f.submit(moves(vec![copy, fill], 0), Default::default()));
    }
    for ticket in tickets {
        assert_ok(
            &ticket
                .wait_timeout(Duration::from_secs(10))
                .expect("host copy stalled"),
        );
    }
    for (region, prefix) in [(&a, 1), (&b, 2)] {
        let data = bytes(region);
        assert_eq!(data[..17], [prefix; 17]);
        assert!(data[17..].iter().all(|byte| (1..=3).contains(byte)));
    }
}

#[test]
fn release_probe_waits_for_the_last_slice_and_owner_destructor() {
    use std::sync::Barrier;

    struct Allocation {
        bytes: Vec<u8>,
        barrier: Arc<Barrier>,
    }
    impl Drop for Allocation {
        fn drop(&mut self) {
            self.barrier.wait();
            self.barrier.wait();
        }
    }

    let f = fabric("release");
    let barrier = Arc::new(Barrier::new(2));
    let mut allocation = Allocation {
        bytes: vec![0; 4096],
        barrier: barrier.clone(),
    };
    let ptr = allocation.bytes.as_mut_ptr();
    // SAFETY: Allocation owns the mapped, stationary backing of the registration.
    let r = unsafe {
        f.register_host(
            ptr,
            4096,
            HostOpts {
                lock: false,
                ..Default::default()
            },
            Some(Arc::new(allocation)),
        )
    }
    .unwrap();
    let slice = r.slice(0, 128).unwrap();
    let released = r.released_probe();
    let slice_released = slice.released_probe();
    drop(r);
    assert!(!released());
    let worker = std::thread::spawn(move || drop(slice));
    barrier.wait();
    let premature = released() || slice_released();
    barrier.wait();
    worker.join().unwrap();
    assert!(!premature);
    assert!(released() && slice_released());
}
