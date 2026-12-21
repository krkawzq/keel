//! Opt-in release-mode measurements. See docs/components/accounting.md.
#![cfg(target_os = "linux")]

use keel_accounting::{HistoryConfig, HistorySession, HistoryStore, PageKey, PromptChain, Stage};
use std::time::Instant;

const PARTITIONS: u64 = 17;
const PENDING: u64 = 500;

type Session = HistorySession<u64, Option<u128>>;

fn measure<T>(label: &str, operation: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let value = operation();
    let elapsed = start.elapsed();
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let kib = |name: &str| {
        status
            .lines()
            .find_map(|line| line.strip_prefix(name))
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap()
            .parse::<u64>()
            .unwrap()
    };
    eprintln!(
        "{label} elapsed={elapsed:?} rss_kib={} peak_kib={}",
        kib("VmRSS:"),
        kib("VmHWM:")
    );
    value
}

fn partition(id: u64) -> Option<u128> {
    Some(u128::from(id % PARTITIONS))
}

// Each group of 47 disjoint paths contains exactly 4,360 pages. Use
// full-width chained hashes, including in the postcard transaction table.
fn path(id: u64) -> Vec<PageKey> {
    let depth = 92 + u32::from(id % 47 < 36);
    let mut key = PageKey(u128::from(id));
    (1..=depth)
        .map(|i| {
            key = key.next(&[i], None);
            key
        })
        .collect()
}

fn populate(groups: u64) -> Session {
    let records = groups * 47;
    let pages = groups * 4360;
    let mut config = HistoryConfig::default();
    config.limits.max_pages = pages;
    config.limits.max_records = records as u32;
    let mut store = HistoryStore::new(config).unwrap();
    for id in 0..records {
        assert!(store.publish(None, partition(id), &path(id)).unwrap());
    }
    let mut source = HistorySession::new(store, 2 << 20);
    for id in 0..PENDING {
        let prompt = PromptChain {
            seed: PageKey(u128::from(id)),
            keys: path(id),
            prepared: true,
            max_extension_pages: 1,
        };
        assert_eq!(
            source.stage(id, None, partition(id), prompt).unwrap(),
            Stage::Staged
        );
    }
    let s = source.stats().pop().unwrap();
    assert_eq!(
        (s.records, s.pages, s.partitions, s.pending_requests),
        (records, pages, PARTITIONS, PENDING)
    );
    eprintln!(
        "records={records} pages={pages} partitions={PARTITIONS} pending={PENDING} active_bytes={} allocated_bytes={}",
        s.active_bytes, s.allocated_bytes
    );
    source
}

fn delta(before: &[u8], after: &[u8]) -> usize {
    const BLOCK: usize = 64 << 10;
    let mut old = before.chunks(BLOCK);
    let mut bytes = if before.len() == after.len() { 0 } else { 8 };
    for chunk in after.chunks(BLOCK) {
        if old.next() != Some(chunk) {
            bytes += chunk.len();
        }
    }
    bytes
}

#[test]
#[ignore = "allocates two full history indexes and migration buffers"]
fn history_migration_scale() {
    let groups = match std::env::var("KEEL_HISTORY_SCALE").as_deref() {
        Err(_) | Ok("small") => 500,
        Ok("full") => 50_000,
        Ok(other) => panic!("unknown scale: {other}"),
    };
    let mut source = measure("populate", || populate(groups));
    let mut slices = vec![];
    loop {
        let start = Instant::now();
        let done = source.precopy().unwrap();
        slices.push(start.elapsed());
        if done {
            break;
        }
    }
    slices.sort_unstable();
    eprintln!(
        "slices={} p99={:?} max={:?}",
        slices.len(),
        slices[99 * slices.len() / 100],
        slices.last().unwrap()
    );
    let origin = Instant::now();
    let frozen = measure("freeze", || source.freeze_migration(origin).unwrap());
    let base = measure("export", || frozen.encode().unwrap());
    eprintln!("base_bytes={}", base.len());
    let staged = Instant::now();
    let shadow = measure("import", || source.read_migration(&base, staged).unwrap());
    for id in 0..PENDING {
        assert_eq!(shadow.observe(id).unwrap().pages, path(id).len() as u32);
    }
    let check = measure("verify_export", || {
        shadow.write_migration(Vec::new(), staged).unwrap()
    });
    assert!(check == base, "round trip changed the image");
    drop(check);
    let before = source.write_migration_tail(Vec::new(), origin).unwrap();
    source.cancel(PENDING - 1);
    let next = measure("cancel_export", || {
        source.write_migration(Vec::new(), origin).unwrap()
    });
    eprintln!("cancel_delta_bytes={}", delta(&base, &next));
    drop(next);
    source.commit(0);
    let end = measure("full_commit_export", || {
        source.write_migration(Vec::new(), origin).unwrap()
    });
    let full_delta = delta(&base, &end);
    eprintln!("full_cancel_and_commit_delta_bytes={full_delta}");
    drop(base);
    let tail = measure("tail_export", || {
        source.write_migration_tail(Vec::new(), origin).unwrap()
    });
    let changed = delta(&before, &tail);
    eprintln!("tail_bytes={} tail_delta_bytes={changed}", tail.len());
    assert!(changed > 0 && changed < full_delta);
    let restored = measure("tail_import", || {
        source
            .read_migration_tail(shadow, staged, &tail, origin)
            .unwrap()
    });
    source.end_migration();
    let check = measure("verify_tail", || {
        restored.write_migration(Vec::new(), origin).unwrap()
    });
    assert!(check == end, "replay changed the image");
}
