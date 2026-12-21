//! CPU-only master migration stress test. See docs/components/pages.md.
#![cfg(feature = "serde")]

use keel_pages::{
    Admit, Coverage, Directory, KindId, KindSet, PageKey, PoolClass, PoolId, PoolSpec, Reclaim,
};
use std::time::Instant;

fn report(phase: &str, start: Instant, bytes: usize) {
    let elapsed = start.elapsed();
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let kib = |key: &str| {
        status.lines().find_map(|line| {
            line.strip_prefix(key)?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
        })
    };
    eprintln!(
        "{phase} seconds={:.4} bytes={bytes} rss_kib={:?} peak_kib={:?}",
        elapsed.as_secs_f64(),
        kib("VmRSS:"),
        kib("VmHWM:")
    );
}

fn pool(dir: &mut Directory, capacity: u32, next: Option<PoolId>) -> PoolId {
    let quotas =
        [KindId(0), KindId(1)].map(|kind| (dir.add_region(kind, capacity).unwrap(), capacity));
    dir.add_pool(&PoolSpec {
        class: if next.is_some() {
            PoolClass::Workspace
        } else {
            PoolClass::Persistent
        },
        quotas: &quotas,
        next,
    })
    .unwrap()
}

fn setting(name: &str, default: u32) -> u32 {
    std::env::var(name).map_or(default, |s| s.parse().unwrap())
}

#[test]
#[ignore = "large CPU and memory benchmark"]
fn directory_round_trip() {
    exercise(false)
}

#[test]
#[ignore = "production-sized directory with writes during precopy and after the cut"]
fn full_directory_precopy() {
    exercise(true)
}

#[test]
fn dirty_writes_across_precopy() {
    exercise_copy(200_000, 40_000, 40_000, true);
}

#[test]
fn aborted_directory_copy_cannot_replace_a_new_capture() {
    let make = || Directory::new(&[Coverage::EveryPage]);
    let mut a = make();
    let mut b = make();
    let mut old = a.migration_precopy().unwrap();
    while !old.advance(&a, 1024).unwrap() {}
    a.migration_stop_delta();
    let mut fresh = a.migration_precopy().unwrap();
    let mut other = b.migration_precopy().unwrap();
    assert!(old.freeze(&mut a).is_err());
    assert!(other.advance(&a, 1024).is_err());
    while !fresh.advance(&a, 1024).unwrap() {}
    fresh.freeze(&mut a).unwrap();
    while !other.advance(&b, 1024).unwrap() {}
    other.freeze(&mut b).unwrap();
}

#[test]
fn wide_prefix_fanout_survives_dirty_root_repair() {
    let kinds = [Coverage::EveryPage, Coverage::EveryPage];
    let mut source = Directory::new(&kinds);
    let persistent = pool(&mut source, 1, None);
    let workspace = pool(&mut source, 32_768, Some(persistent));
    let insert = |dir: &mut Directory, i| {
        let lease = dir
            .admit(&Admit {
                keys: &[],
                use_pages: 0,
                need: KindSet::new(),
                workspace,
                new_pages: 1,
                private: &[],
                accounted: 0,
            })
            .unwrap();
        dir.seal(lease, PageKey(i), &[]).unwrap();
        dir.release(lease).unwrap();
    };
    for i in 1..32_768 {
        insert(&mut source, i);
    }
    let mut copy = source.migration_precopy().unwrap();
    while !copy.advance(&source, 4096).unwrap() {}
    insert(&mut source, 32_768);
    let origin = Instant::now();
    let mut bytes = Vec::new();
    copy.freeze(&mut source)
        .unwrap()
        .export(origin, &mut bytes)
        .unwrap();
    assert!(bytes == source.migration_export(origin).unwrap());
    let mut target = Directory::new(&kinds);
    target.migration_import(&bytes, origin).unwrap();
    for i in 1..=32_768 {
        assert!(target.owner(PageKey(i), KindId(0)).is_some());
    }
}

fn exercise(precopy: bool) {
    let slots = setting("KEEL_BENCH_SLOTS", 3_000_000);
    let storage = setting("KEEL_BENCH_STORAGE", slots / 2);
    let pages = setting("KEEL_BENCH_PAGES", 1_000_000);
    exercise_copy(slots, storage, pages, precopy)
}
fn exercise_copy(slots: u32, storage: u32, pages: u32, precopy: bool) {
    assert!(slots > storage && pages <= slots && storage >= 20);
    eprintln!("slots_per_kind={slots} storage_per_kind={storage} pages={pages}");
    let kinds = [Coverage::EveryPage, Coverage::EveryPage, Coverage::Request];
    let start = Instant::now();
    let mut dir = Directory::new(&kinds);
    let part = |n: u32, i: u32, count: u32| n / count + u32::from(i < n % count);
    let mut workspaces = Vec::new();
    for i in 0..10 {
        let persistent = pool(&mut dir, part(storage, i, 10), None);
        for j in 2 * i..2 * i + 2 {
            let capacity = part(slots - storage, j, 20);
            let ws = pool(&mut dir, capacity, Some(persistent));
            workspaces.push((ws, capacity));
        }
    }
    dir.add_region(KindId(2), 10_000).unwrap();
    report("register", start, 0);
    let start = Instant::now();
    let mut samples = Vec::new();
    let mut moves = Vec::new();
    for (i, (workspace, capacity)) in workspaces.into_iter().enumerate() {
        let mut left = part(pages, i as u32, 20);
        let mut key = PageKey(i as u128 + 1);
        while left > 0 {
            let count = left.min(512);
            assert!(count <= capacity);
            let lease = dir
                .admit(&Admit {
                    keys: &[],
                    use_pages: 0,
                    need: KindSet::new(),
                    workspace,
                    new_pages: count,
                    private: &[],
                    accounted: 0,
                })
                .unwrap();
            for n in 0..count {
                key = key.next(&[left, n], None);
                dir.seal(lease, key, &[]).unwrap();
            }
            dir.release(lease).unwrap();
            if left > capacity {
                moves.clear();
                let st = dir.reclaim(
                    &Reclaim {
                        pool: workspace,
                        kind: KindId(0),
                        target_free: capacity,
                        max_nodes: 1,
                    },
                    &mut moves,
                );
                assert_eq!(st.tickets, 1);
                assert!(dir.finish_checked(moves[0].ticket, true).unwrap());
            }
            left -= count;
        }
        if pages > i as u32 {
            samples.push((
                key,
                dir.owner(key, KindId(0)).unwrap(),
                dir.owner(key, KindId(1)).unwrap(),
            ));
        }
    }
    assert_eq!(dir.page_count(), pages as usize);
    report("populate", start, 0);
    if precopy {
        const ACTIVE: usize = 520;
        let extra = pool(&mut dir, 40_000, Some(PoolId(0)));
        let write = |d: &mut Directory, n: u32| {
            let l = d
                .admit(&Admit {
                    keys: &[],
                    use_pages: 0,
                    need: KindSet::new(),
                    workspace: extra,
                    new_pages: 32,
                    private: &[],
                    accounted: 0,
                })
                .unwrap();
            let mut key = PageKey((1u128 << 93) + n as u128);
            for i in 0..32 {
                key = key.next(&[n, i], None);
                d.seal(l, key, &[]).unwrap();
            }
            (l, key)
        };
        let mut source_leases = Vec::new();
        let start = Instant::now();
        let mut copy = dir.migration_precopy().unwrap();
        let mut slices = Vec::new();
        loop {
            let tick = Instant::now();
            let complete = copy.advance(&dir, 4 << 20).unwrap();
            slices.push(tick.elapsed());
            if source_leases.len() < ACTIVE {
                source_leases.push(write(&mut dir, source_leases.len() as u32));
            }
            if complete {
                break;
            }
        }
        slices.sort_unstable();
        eprintln!(
            "slices={} p50={:?} p99={:?} max={:?}",
            slices.len(),
            slices[slices.len() / 2],
            slices[99 * slices.len() / 100],
            slices.last().unwrap()
        );
        report("copy", start, 0);
        let cut = Instant::now();
        let frozen = copy.freeze(&mut dir).unwrap();
        dir.migration_start_delta().unwrap();
        report("freeze", cut, 0);
        let begin = Instant::now();
        let mut bytes = Vec::new();
        frozen.export(cut, &mut bytes).unwrap();
        report("serialize_frozen", begin, bytes.len());
        if pages < 100_000 {
            assert_eq!(dir.migration_export(cut).unwrap(), bytes)
        }
        let mut target = Directory::new(&kinds);
        let begin = Instant::now();
        target.migration_import(&bytes, cut).unwrap();
        report("stage_base", begin, bytes.len());
        drop(bytes);
        for (lease, _) in source_leases.drain(..) {
            dir.release(lease).unwrap();
        }
        for i in 0..ACTIVE {
            source_leases.push(write(&mut dir, (ACTIVE + i) as u32));
        }
        let begin = Instant::now();
        let delta = dir.migration_delta(cut).unwrap();
        report("final_capture", begin, delta.len());
        let begin = Instant::now();
        target.migration_apply_delta(&delta, cut).unwrap();
        report("final_apply", begin, delta.len());
        assert_eq!(dir.page_count(), target.page_count());
        for (key, a, b) in samples {
            assert_eq!(target.owner(key, KindId(0)), Some(a));
            assert_eq!(target.owner(key, KindId(1)), Some(b));
        }
        for (lease, key) in source_leases {
            assert_eq!(target.owner(key, KindId(0)), dir.owner(key, KindId(0)));
            target.release(lease).unwrap();
            dir.release(lease).unwrap();
        }
        if pages < 100_000 {
            assert_eq!(
                dir.migration_export(cut).unwrap(),
                target.migration_export(cut).unwrap()
            )
        }
        return;
    }
    let now = Instant::now();
    let image = dir.migration_export(now).unwrap();
    report("export", now, image.len());
    drop(dir);
    let mut target = Directory::new(&kinds);
    let start = Instant::now();
    target.migration_import(&image, now).unwrap();
    report("import", start, image.len());
    assert_eq!(target.page_count(), pages as usize);
    for (key, a, b) in samples {
        assert_eq!(target.owner(key, KindId(0)), Some(a));
        assert_eq!(target.owner(key, KindId(1)), Some(b));
    }
}

#[test]
#[ignore = "measures 64 KiB block churn for complete images"]
fn append_one_page() {
    let pages = setting("KEEL_BENCH_PAGES", 1_000_000);
    let kinds = [Coverage::EveryPage, Coverage::EveryPage];
    let mut dir = Directory::new(&kinds);
    let persistent = pool(&mut dir, 1, None);
    let workspace = pool(&mut dir, pages + 1, Some(persistent));
    let mut key = PageKey(1);
    let mut write = |dir: &mut Directory, count: u32| {
        let lease = dir
            .admit(&Admit {
                keys: &[],
                use_pages: 0,
                need: KindSet::new(),
                workspace,
                new_pages: count,
                private: &[],
                accounted: 0,
            })
            .unwrap();
        for i in 0..count {
            key = key.next(&[i], None);
            dir.seal(lease, key, &[]).unwrap();
        }
        dir.release(lease).unwrap();
    };
    for i in (0..pages).step_by(512) {
        write(&mut dir, (pages - i).min(512));
    }
    let now = Instant::now();
    let before = dir.migration_export(now).unwrap();
    write(&mut dir, 1);
    let after = dir.migration_export(now).unwrap();
    const PART: usize = 64 * 1024;
    let total = after.len().max(before.len()).div_ceil(PART);
    let same = before
        .chunks(PART)
        .zip(after.chunks(PART))
        .filter(|(a, b)| a == b)
        .count();
    eprintln!(
        "pages={pages} before={} after={} changed_blocks={} total_blocks={total}",
        before.len(),
        after.len(),
        total - same
    );
    let mut target = Directory::new(&kinds);
    target.migration_import(&after, now).unwrap();
    assert_eq!(target.page_count(), pages as usize + 1);
    assert_eq!(target.owner(key, KindId(0)), dir.owner(key, KindId(0)));
}
