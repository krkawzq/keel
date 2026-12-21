//! Throughput, eviction and restoration of the page directory.

mod common;
use common::*;

use std::hint::black_box;
use std::time::{Duration, Instant};

use keel_pages::{
    Admit, Coverage, Directory, KindId, KindSet, Locations, PageKey, PoolClass, PoolSpec, Reclaim,
    RestoreReport, Restored, Salt, SlotId, chain,
};

const PAGE_TOKENS: usize = 64;

fn report(name: &str, n: u64, unit: &str, t: Duration) {
    let per = t.as_secs_f64() * 1e9 / n as f64;
    let rate = n as f64 / t.as_secs_f64();
    println!(
        "{name:<44} {n:>10} {unit:<6} {:>10.3} ms  {per:>10.1} ns/{unit}  {:>8.2} M{unit}/s",
        t.as_secs_f64() * 1e3,
        rate / 1e6
    );
}

fn bench_keys() {
    let tokens: Vec<u32> = (0..1u32 << 20)
        .map(|i| i.wrapping_mul(2_654_435_761))
        .collect();
    let mut out = Vec::new();
    let salt = Salt::new(1, b"");
    chain(salt, &tokens, PAGE_TOKENS, &|_| None, &mut out);
    let rounds = 20;
    let t = Instant::now();
    for _ in 0..rounds {
        chain(salt, black_box(&tokens), PAGE_TOKENS, &|_| None, &mut out);
        black_box(&out);
    }
    let t = t.elapsed() / rounds;
    report("key chain, 1M tokens (16384 pages)", 1 << 20, "token", t);
}

fn bench_query() {
    let n = 16384;
    let (mut d, w, _) = directory(2 * n as u32, false);
    let mut keys = Vec::new();
    keys_after(PageKey(1), [0, 0], n, &mut keys);
    let t = Instant::now();
    write(&mut d, w, &keys, 0);
    report(
        "seal, one lease, 16384 pages",
        n as u64,
        "seal",
        t.elapsed(),
    );

    bench_hit(&mut d, w, &keys, "open");
    let region = d.owner(keys[0], KV).unwrap().region();
    let generation = d
        .exclude_extent(region, (n as u32 + 64)..2 * n as u32)
        .unwrap();
    assert!(d.extent_drained(region, generation));
    bench_hit(&mut d, w, &keys, "drained");
}

fn bench_hit(d: &mut Directory, w: keel_pages::PoolId, keys: &[PageKey], state: &str) {
    let n = keys.len();
    println!("Workspace extension: {state}");
    let rounds = 2000;
    let t = Instant::now();
    for _ in 0..rounds {
        black_box(d.query(black_box(keys), KindSet::new()));
    }
    report("query, 16384-page hit", rounds, "query", t.elapsed());

    // A miss half way: the binary search does the same number of probes.
    let mut half = keys[..n / 2].to_vec();
    keys_after(keys[n / 2 - 1], [9, 9], n / 2, &mut half);
    let t = Instant::now();
    for _ in 0..rounds {
        black_box(d.query(black_box(&half), KindSet::new()));
    }
    report(
        "query, 16384 keys, 8192-page hit",
        rounds,
        "query",
        t.elapsed(),
    );

    let mut loc = Locations::new();
    let rounds = 200;
    let t = Instant::now();
    for _ in 0..rounds {
        black_box(d.locate(keys, 0..n as u32, &mut loc));
    }
    report(
        "locate, 16384 pages",
        rounds * n as u64,
        "page",
        t.elapsed(),
    );

    let rounds = 200;
    let t = Instant::now();
    for _ in 0..rounds {
        let l = d
            .admit(&Admit {
                keys,
                use_pages: n as u32,
                need: KindSet::new(),
                workspace: w,
                new_pages: 64,
                private: &[],
                accounted: 0,
            })
            .unwrap();
        d.release(l).unwrap();
    }
    report(
        "admit + release, 16384-page hit",
        rounds,
        "lease",
        t.elapsed(),
    );
}

fn bench_restore(roots: u32) {
    let pages = tree_pages(roots);
    let capacity = (pages + pages / 16) as u32;
    let baseline = rss_bytes();
    let mut entries = Vec::with_capacity(pages as usize);
    let mut d = Directory::new(&[Coverage::EveryPage]);
    let region = d.add_region(KV, capacity).unwrap();
    d.add_pool(&PoolSpec {
        class: PoolClass::Persistent,
        quotas: &[(region, capacity)],
        next: None,
    })
    .unwrap();
    let mut keys = Vec::with_capacity(ROOT_PAGES + BRANCH_PAGES);
    for root in 0..roots {
        for branch in 0..BRANCHES {
            branch_keys(root, branch, &mut keys);
            let start = if branch == 0 { 0 } else { ROOT_PAGES };
            for i in start..keys.len() {
                let index = entries.len() as u32;
                entries.push(Restored {
                    span: None,
                    slot: SlotId::new(region, index),
                    key: keys[i],
                    prev: i.checked_sub(1).map(|i| keys[i]),
                    kind: KV,
                    pool: None,
                    stamp: Some(u64::from(index)),
                });
            }
        }
    }
    // Reports can arrive before their predecessors.
    entries.reverse();
    let start = Instant::now();
    let restored = d.restore(black_box(&entries)).unwrap();
    let elapsed = start.elapsed();
    assert_eq!(
        restored,
        RestoreReport {
            pages: pages as u32,
            copies: pages as u32,
            ..RestoreReport::default()
        }
    );
    assert_eq!(d.node_count(), (roots * (BRANCHES + 1)) as usize);
    drop(entries);
    let rss = rss_bytes();
    report(
        "restore, branching tree (64 + 19 x 256)",
        pages,
        "entry",
        elapsed,
    );
    println!(
        "restore RSS: {:.1} MiB total, {:.1} B/page above baseline, {} nodes",
        rss as f64 / (1024.0 * 1024.0),
        rss.saturating_sub(baseline) as f64 / pages as f64,
        d.node_count()
    );
}

fn bench_eviction(roots: u32) {
    let pages = tree_pages(roots);
    let slots = (pages + pages / 16) as u32;

    // Unregistering from a last pool: leaf deletion and merging.
    let rss0 = rss_bytes();
    let (mut d, w, _) = directory(slots, false);
    let t = build(&mut d, w, roots);
    report("seal, branching tree (64 + 19 x 256)", pages, "seal", t);
    let rss = rss_bytes().saturating_sub(rss0);
    println!(
        "{:<44} {pages:>10} pages  {} nodes  tables {:.1} B/page  RSS {:.1} B/page",
        "memory",
        d.node_count(),
        d.memory() as f64 / pages as f64,
        rss as f64 / pages as f64
    );
    let mut moves = Vec::new();
    let t = Instant::now();
    let r = d.reclaim(
        &Reclaim {
            pool: w,
            kind: KV,
            target_free: slots,
            max_nodes: u32::MAX,
        },
        &mut moves,
    );
    let t = t.elapsed();
    assert_eq!(d.page_count(), 0);
    report(
        "unregister + merge, last pool",
        u64::from(r.pages_removed),
        "page",
        t,
    );
    report("  same, per node", u64::from(r.nodes), "node", t);
    drop(d);

    // Eviction down a chain: workspace to host with moves, then finishing.
    let (mut d, w, host) = directory(slots, true);
    build(&mut d, w, roots);
    moves.clear();
    let t = Instant::now();
    let r = d.reclaim(
        &Reclaim {
            pool: w,
            kind: KV,
            target_free: slots,
            max_nodes: u32::MAX,
        },
        &mut moves,
    );
    report(
        "evict to next pool (plan moves)",
        u64::from(r.moves),
        "page",
        t.elapsed(),
    );
    let mut tickets: Vec<_> = moves.iter().map(|m| m.ticket).collect();
    tickets.dedup();
    let t = Instant::now();
    for &tk in &tickets {
        d.finish(tk, true).unwrap();
    }
    report("finish moves", u64::from(r.moves), "page", t.elapsed());
    assert_eq!(d.pool_stats(host.unwrap()).used as u64, pages);
}

fn bench_two_copies(roots: u32) {
    let pages = tree_pages(roots);
    let slots = (pages + pages / 16) as u32;
    let rss0 = rss_bytes();
    let mut d = Directory::new(&[Coverage::EveryPage; 2]);
    let kv = d.add_region(KV, slots).unwrap();
    let second = d.add_region(KindId(1), slots).unwrap();
    let w = d
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(kv, slots), (second, slots)],
            next: None,
        })
        .unwrap();
    build(&mut d, w, roots);
    assert_eq!(u64::from(d.pool_stats(w).used), pages * 2);
    let rss = rss_bytes().saturating_sub(rss0);
    println!(
        "memory, two EveryPage kinds {pages:>10} pages  {} nodes  tables {:.1} B/page  RSS {:.1} B/page",
        d.node_count(),
        d.memory() as f64 / pages as f64,
        rss as f64 / pages as f64
    );
}

/// Measure page directory operations at a configurable tree size.
#[derive(clap::Parser)]
struct Args {
    #[arg(value_enum, default_value = "all")]
    case: Case,
    /// Each root adds 4,928 pages.
    #[arg(long, env = "KEEL_PAGES_BENCH_ROOTS", default_value_t = 2048, value_parser = common::roots)]
    roots: u32,
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum Case {
    All,
    Keys,
    Query,
    Eviction,
    TwoCopies,
    Mixed,
    Restore,
}

fn main() {
    let Args { case, roots } = keel_bench::parse(env!("CARGO_CRATE_NAME"));
    match case {
        Case::Keys => bench_keys(),
        Case::Query => bench_query(),
        Case::Eviction => bench_eviction(roots),
        Case::TwoCopies => bench_two_copies(roots),
        Case::Mixed => mixed::run(roots, mixed::Traffic::default()),
        Case::Restore => bench_restore(roots),
        Case::All => {
            bench_keys();
            bench_query();
            bench_eviction(roots);
            isolated(roots, &["two-copies"]);
            mixed::run(roots, mixed::Traffic::default());
            isolated(roots, &["restore"]);
        }
    }
}
