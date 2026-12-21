use keel_pages::{IndexSize, PageKey, PrefixIndex};
use std::collections::HashMap;
const UNLIMITED: IndexSize = IndexSize {
    records: u32::MAX,
    pages: u64::MAX,
};

#[test]
fn short_visits_and_branch_eviction_preserve_the_suffix_age() {
    let mut index = PrefixIndex::default();
    let a = [1, 2, 3, 4, 5, 6].map(PageKey);
    let b = [1, 2, 3, 7, 8].map(PageKey);
    index.assign('a', &a, 1);
    index.assign('b', &a, 2);
    index.assign('a', &a[..2], 3);
    assert_eq!(index.lookup('a', &a, |t| t > 1), 2);
    assert_eq!(index.observe('a', &b, 4, |_| true), 3);
    assert_eq!(index.lookup('a', &a, |t| t > 1), 3);
    assert_eq!(index.lookup('b', &a, |t| t > 1), 6);
    assert_eq!(index.sweep(UNLIMITED, 1, |t| t > 1).pages, 3);
    assert_eq!(index.lookup('a', &a, |_| true), 3);
    assert_eq!(index.lookup('a', &b, |_| true), 5);
    assert_eq!(index.trim('b', IndexSize::default(), |_| true).pages, 6);
    assert_eq!(index.size().pages, 5);
    assert_eq!(index.scope_count(), 1);
}

#[test]
fn independent_prefix_scopes_match_a_per_page_clock() {
    let mut index = PrefixIndex::default();
    let mut model = HashMap::new();
    let mut seed = 13u64;
    let mut rand = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 32) as u32
    };
    let paths: Vec<_> = (0..48)
        .map(|i| {
            let mut k = PageKey(0);
            (0..113)
                .map(|j| {
                    k = k.next(
                        &[if j == 32 {
                            i % 4
                        } else if j == 77 {
                            i
                        } else {
                            0
                        }],
                        None,
                    );
                    k
                })
                .collect::<Vec<_>>()
        })
        .collect();
    for t in 1..20001u32 {
        let scope = rand() % 7;
        let keys = &paths[rand() as usize % paths.len()][..(rand() % 114) as usize];
        let before = t.saturating_sub(rand() % 250);
        let expected = keys
            .iter()
            .take_while(|&&k| model.get(&(scope, k)).is_some_and(|&v| v >= before))
            .count();
        assert_eq!(
            index.observe(scope, keys, t, |v| v >= before),
            expected as u32
        );
        for &k in keys {
            model.insert((scope, k), t);
        }
        if t % 41 == 0 {
            let cutoff = t.saturating_sub(150);
            index.sweep(UNLIMITED, u32::MAX, |stamp| stamp >= cutoff);
            model.retain(|_, stamp| *stamp >= cutoff);
        }
        if t % 71 == 0 {
            index.trim(scope, UNLIMITED, |stamp| stamp >= before);
            model.retain(|&(s, _), stamp| s != scope || *stamp >= before);
        }
        assert_eq!(index.size().pages, model.len() as u64);
    }
    index.sweep(IndexSize::default(), u32::MAX, |_| true);
    assert_eq!(index.size(), IndexSize::default());
    assert_eq!(index.scope_count(), 0);
}

#[test]
fn global_and_local_pressure_evict_only_the_oldest_ranges() {
    let mut index = PrefixIndex::default();
    let keys: Vec<_> = (1..=200).map(PageKey).collect();
    index.assign(1, &keys, 10);
    index.assign(2, &keys, 20);
    index.assign(1, &keys[..70], 30);
    let mut runs = vec![];
    index.visit(1, &keys[..150], |range, t| {
        runs.push((range, t));
        true
    });
    assert_eq!(runs, [(0..70, 30), (70..150, 10)]);
    let removed = index.sweep(
        IndexSize {
            pages: 270,
            ..UNLIMITED
        },
        1,
        |_| true,
    );
    assert_eq!(
        removed,
        IndexSize {
            pages: 130,
            records: 1
        }
    );
    assert_eq!(index.lookup(2, &keys, |_| true), 200);
    assert_eq!(index.lookup(1, &keys, |_| true), 70);
    index.trim(2, IndexSize::default(), |_| true);
    assert_eq!(index.lookup(1, &keys, |_| true), 70);
    index.assign(1, &keys, 40);
    assert_eq!(
        index.size(),
        IndexSize {
            pages: 200,
            records: 1
        }
    );
}

#[test]
fn bounded_maintenance_distinguishes_expiry_from_pressure() {
    let mut index = PrefixIndex::default();
    for n in 0..8u32 {
        index.assign(n % 2, &[PageKey(n.into())], n);
    }
    assert_eq!(index.oldest(), Some((0, 0)));
    assert_eq!(index.oldest_in(1), Some(1));
    let one = IndexSize {
        records: 1,
        pages: 1,
    };
    let local = index.trim_bounded(1, one, 2, |t| t >= 2);
    assert_eq!(local.expired, one);
    assert_eq!(local.evicted, one);
    assert!(local.more);
    assert_eq!(index.oldest(), Some((0, 0)));
    assert_eq!(index.oldest_in(1), Some(5));
    let probe = index.sweep_bounded(UNLIMITED, usize::MAX, 0, |t| t >= 4);
    assert_eq!(probe.removed(), IndexSize::default());
    assert!(probe.more);
    let global = index.sweep_bounded(UNLIMITED, usize::MAX, 2, |t| t >= 4);
    assert_eq!(
        global.expired,
        IndexSize {
            records: 2,
            pages: 2
        }
    );
    assert_eq!(global.evicted, IndexSize::default());
    assert!(!global.more);
    assert_eq!(index.oldest(), Some((0, 4)));
    assert_eq!(index.oldest_in(1), Some(5));
    assert!(!index.trim_bounded(1, one, 1, |_| true).more);
    assert_eq!(index.oldest_in(1), Some(7));
    assert_eq!(index.oldest(), Some((0, 4)));
}

#[test]
fn byte_limit_counts_shared_blocks_once_and_spares_reusable_capacity() {
    let keys: Vec<_> = (1..=4096).map(PageKey).collect();
    let mut index = PrefixIndex::default();
    index.assign(0, &keys, 1);
    let one = index.active_bytes();
    assert!(one >= keys.len() * size_of::<PageKey>());
    for n in 1..1000 {
        index.assign(n, &keys, n);
    }
    assert!(index.active_bytes() < one * 100);
    assert!(index.active_bytes() <= index.memory());
    let mut removed = 0;
    loop {
        let report = index.sweep_bounded(UNLIMITED, one, 13, |_| true);
        assert!(report.evicted.records <= 13);
        removed += report.evicted.records;
        if !report.more {
            break;
        }
    }
    assert_eq!(removed, 999);
    assert_eq!(index.oldest(), Some((999, 999)));
    assert_eq!(index.active_bytes(), one);
    assert!(index.memory() > one);
    assert_eq!(index.lookup(999, &keys, |_| true), 4096);
    assert_eq!(
        index
            .sweep_bounded(UNLIMITED, 0, 1, |_| true)
            .evicted
            .records,
        1
    );
    assert_eq!(index.active_bytes(), 0);
    assert_eq!(index.oldest(), None);
    assert_eq!(index.oldest_in(999), None);
}
