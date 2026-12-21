//! Independent scoped coverage alongside physical split and merge traffic.

mod common;
use common::*;

use std::time::Instant;

use keel_pages::{
    Admit, Coverage, Directory, KindSet, LeaseId, PageKey, PoolClass, PoolId, PoolSpec,
    PrefixIndex, Reclaim,
};

const HOT_PCT: u32 = 30;

fn admit(d: &mut Directory, w: PoolId, keys: &[PageKey], used: u32, new_pages: u32) -> LeaseId {
    d.admit(&Admit {
        keys,
        use_pages: used,
        need: KindSet::new(),
        workspace: w,
        new_pages,
        private: &[],
        accounted: 0,
    })
    .unwrap()
}

fn last_pool() -> (Directory, PoolId) {
    let mut d = Directory::new(&[Coverage::EveryPage]);
    let r = d.add_region(KV, 1 << 16).unwrap();
    let w = d
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(r, 1 << 16)],
            next: None,
        })
        .unwrap();
    (d, w)
}

/// Unregisters the pool's tail leaf.
fn evict_one(d: &mut Directory, w: PoolId) {
    let r = d.reclaim(
        &Reclaim {
            pool: w,
            kind: KV,
            target_free: d.available(w, KV) + 1,
            max_nodes: 1,
        },
        &mut Vec::new(),
    );
    assert_eq!(r.nodes, 1);
}

/// A 256-page leaf covered by `n` salts, pinned by a lease without a salt.
/// Each round forks it at a random depth (a split) and unregisters the fork
/// (a merge of the two halves).
fn bench_hot(n: u32, rounds: u32) {
    let (mut d, w) = last_pool();
    let mut keys = Vec::new();
    keys_after(PageKey(7), [7, 7], 256, &mut keys);
    write(&mut d, w, &keys, 0);
    let mut history = PrefixIndex::default();
    let mut cover = Latencies::default();
    let t = Instant::now();
    for i in 0..n {
        cover.record(|| history.assign(salt(i), &keys, 1));
    }
    let wall = t.elapsed();
    let hold = admit(&mut d, w, &keys, 256, 0);
    let records = history.size().records;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let (mut split, mut merge) = (Latencies::default(), Latencies::default());
    let mut peak = records;
    let start = Instant::now();
    for round in 0..rounds {
        let h = 1 + rng.below(255);
        let l = admit(&mut d, w, &keys, h, 1);
        let k = keys[h as usize - 1].next(&[round, 0xdead], None);
        split.record(|| d.seal(l, k, &[])).unwrap();
        peak = peak.max(history.size().records);
        d.release(l).unwrap();
        merge.record(|| evict_one(&mut d, w));
        assert_eq!(d.node_count(), 1);
    }
    let wall2 = start.elapsed();
    d.release(hold).unwrap();
    d.check_invariants().unwrap();
    println!(
        "hot: {n} salts on one 256-page leaf, {records} records, peak {peak}, {} indexed keys",
        history.size().pages
    );
    cover.report("  coverage update", wall);
    split.report("  split (seal)", wall2);
    merge.report("  merge (reclaim)", wall2);
}

/// Merge a physical branch while the independently indexed branch stays live.
fn bench_worst_merge(n: u32, rounds: u32) {
    let mut merge = Latencies::default();
    let start = Instant::now();
    let mut moved = 0;
    for round in 0..rounds {
        let (mut d, w) = last_pool();
        let mut keys = Vec::new();
        keys_after(PageKey(9), [9, round], 256, &mut keys);
        write(&mut d, w, &keys, 0);
        let fork = admit(&mut d, w, &keys, 128, 1);
        d.seal(fork, keys[127].next(&[round, 0xbeef], None), &[])
            .unwrap();
        d.release(fork).unwrap();
        let mut history = PrefixIndex::default();
        for i in 0..n {
            history.assign(salt(i), &keys, 1);
        }
        let hold = admit(&mut d, w, &keys, 256, 0);
        let before = history.size().records;
        merge.record(|| evict_one(&mut d, w));
        moved = before - history.size().records;
        assert_eq!(d.node_count(), 1);
        d.release(hold).unwrap();
        d.check_invariants().unwrap();
    }
    println!("worst merge: {n} scopes, {moved} records changed");
    merge.report("  merge (reclaim)", start.elapsed());
}

/// Memory of the tree, then of 100k salts' coverage over it.
fn bench_memory(salted: bool, roots: u32) {
    let pages = tree_pages(roots);
    let slots = (pages + pages / 16) as u32;
    let rss0 = rss_bytes();
    let (mut d, w, _) = directory(slots, false);
    let mode = if salted { "share" } else { "none" };
    build(&mut d, w, roots);
    let rss1 = rss_bytes();
    let tree = d.memory();
    println!(
        "memory {}: {pages} pages, {} nodes, tables {:.1} B/page, RSS {:.1} B/page",
        mode,
        d.node_count(),
        tree as f64 / pages as f64,
        rss1.saturating_sub(rss0) as f64 / pages as f64
    );
    if !salted {
        return;
    }
    let mut rng = Rng(MIX_SEED);
    let mut keys = Vec::with_capacity(ROOT_PAGES + BRANCH_PAGES);
    let hot = HOT_ROOTS.min(roots);
    let t = Instant::now();
    let mut history = PrefixIndex::default();
    let per_salt = 4;
    for i in 0..SALTS {
        for _ in 0..per_salt {
            let r = if rng.below(100) < HOT_PCT {
                rng.below(hot)
            } else {
                rng.below(roots)
            };
            branch_keys(r, rng.below(BRANCHES), &mut keys);
            let used = 1 + rng.below(keys.len() as u32);
            history.assign(salt(i), &keys[..used as usize], 1);
        }
    }
    let elapsed = t.elapsed();
    let rss2 = rss_bytes();
    let totals = history.size();
    let salt_mem = history.memory();
    println!(
        "memory {}: {} salts x {per_salt} admissions in {:.3} s ({:.0} ns each): {} records, \
         {} indexed pages; active {:.1} MiB, allocated {:.1} MiB = {:.1} B/record, RSS +{:.1} MiB = {:.1} B/record",
        mode,
        history.scope_count(),
        elapsed.as_secs_f64(),
        elapsed.as_nanos() as f64 / f64::from(SALTS * per_salt),
        totals.records,
        totals.pages,
        history.active_bytes() as f64 / (1 << 20) as f64,
        salt_mem as f64 / (1 << 20) as f64,
        salt_mem as f64 / totals.records as f64,
        rss2.saturating_sub(rss1) as f64 / (1 << 20) as f64,
        rss2.saturating_sub(rss1) as f64 / totals.records as f64,
    );
    println!(
        "memory {}: tables per page with salts {:.1} B (without {:.1} B)",
        mode,
        (d.memory() + salt_mem) as f64 / pages as f64,
        tree as f64 / pages as f64
    );
}

/// Measure the generic codec separately from filesystem and checksum costs.
fn bench_snapshot(scopes: u32) {
    use std::io::{Read, Write};
    let mut index = PrefixIndex::default();
    let mut keys = Vec::new();
    keys_after(PageKey(8), [5, 7], 128, &mut keys);
    for i in 0..scopes {
        index.assign(salt(i), &keys, 1u64);
        index.assign(salt(i), &keys[..32], 2u64);
    }
    let mut data = Vec::new();
    let start = Instant::now();
    let size = index
        .write_snapshot(
            &mut data,
            |_, _| true,
            |out, s, t| {
                out.write_all(&s.to_le_bytes())?;
                out.write_all(&t.to_le_bytes())
            },
        )
        .unwrap();
    let write = start.elapsed();
    let start = Instant::now();
    let restored = PrefixIndex::read_snapshot(&mut data.as_slice(), size, |input| {
        let mut s = [0; 16];
        let mut t = [0; 8];
        input.read_exact(&mut s)?;
        input.read_exact(&mut t)?;
        Ok((u128::from_le_bytes(s), u64::from_le_bytes(t)))
    })
    .unwrap();
    let read = start.elapsed();
    assert_eq!(restored.size(), size);
    for i in 0..scopes {
        assert_eq!(restored.lookup(salt(i), &keys, |t| t == 2), 32);
    }
    println!(
        "snapshot scopes={scopes} records={} pages={} bytes={} write_ms={:.3} read_ms={:.3}",
        size.records,
        size.pages,
        data.len(),
        write.as_secs_f64() * 1e3,
        read.as_secs_f64() * 1e3
    );
}

/// Billing-salt coverage, split/merge cost and per-record memory.
#[derive(clap::Parser)]
struct Args {
    #[arg(value_enum, default_value = "all")]
    case: Case,
    /// Each root adds 4,928 pages.
    #[arg(long, env = "KEEL_PAGES_BENCH_ROOTS", default_value_t = 2048, value_parser = common::roots)]
    roots: u32,
    /// Covering salts for hot, worst-merge and snapshot.
    #[arg(long, default_value_t = 100_000, value_parser = clap::value_parser!(u32).range(1..))]
    salts: u32,
    /// Coverage policy for mixed and memory.
    #[arg(long, value_enum, default_value = "share")]
    policy: Policy,
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum Case {
    All,
    Hot,
    WorstMerge,
    Snapshot,
    Mixed,
    Memory,
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum Policy {
    None,
    Share,
}

fn main() {
    let Args {
        case,
        roots,
        salts,
        policy,
    } = keel_bench::parse(env!("CARGO_CRATE_NAME"));
    let salted = matches!(policy, Policy::Share);
    match case {
        Case::Hot => bench_hot(salts, 200),
        Case::Snapshot => bench_snapshot(salts),
        Case::WorstMerge => bench_worst_merge(salts, 5),
        Case::Mixed => mixed::run(
            roots,
            mixed::Traffic {
                hot_pct: HOT_PCT,
                salted,
            },
        ),
        Case::Memory => bench_memory(salted, roots),
        Case::All => {
            isolated(roots, &["snapshot", "--salts", &salts.to_string()]);
            for n in ["10000", "100000"] {
                isolated(roots, &["hot", "--salts", n]);
                isolated(roots, &["worst-merge", "--salts", n]);
            }
            for mode in ["none", "share"] {
                isolated(roots, &["mixed", "--policy", mode]);
                isolated(roots, &["memory", "--policy", mode]);
            }
        }
    }
}
