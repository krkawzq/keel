//! Shared tree geometry, traffic parameters and latency accounting.
pub mod mixed;
use keel_pages::{
    Admit, Coverage, Directory, KindId, KindSet, PageKey, PoolClass, PoolId, PoolSpec,
};
use std::time::{Duration, Instant};

pub const SALTS: u32 = 100_000;
pub const HOT_ROOTS: u32 = 4;
pub const MIX_SEED: u64 = 0xb6ac_c751_45aa_1097;

pub fn salt(i: u32) -> u128 {
    0x5a17_0000_0000 + u128::from(i)
}

pub const KV: KindId = KindId(0);
pub const ROOT_PAGES: usize = 64;
pub const BRANCH_PAGES: usize = 256;
pub const BRANCHES: u32 = 19;

pub fn rss_bytes() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmRSS:"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok())
        })
        .map_or(0, |kb| kb * 1024)
}

/// One workspace over a single KV region, optionally evicting into a host
/// pool of the same size.
pub fn directory(slots: u32, chained: bool) -> (Directory, PoolId, Option<PoolId>) {
    let mut d = Directory::new(&[Coverage::EveryPage]);
    let wr = d.add_region(KV, slots).unwrap();
    let host = chained.then(|| {
        let hr = d.add_region(KV, slots).unwrap();
        d.add_pool(&PoolSpec {
            class: PoolClass::Persistent,
            quotas: &[(hr, slots)],
            next: None,
        })
        .unwrap()
    });
    let w = d
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(wr, slots)],
            next: host,
        })
        .unwrap();
    (d, w, host)
}

pub fn keys_after(prev: PageKey, tag: [u32; 2], n: usize, out: &mut Vec<PageKey>) {
    let mut k = prev;
    for i in 0..n {
        k = k.next(&[tag[0], tag[1], i as u32], None);
        out.push(k);
    }
}

pub fn branch_keys(root: u32, branch: u32, out: &mut Vec<PageKey>) {
    out.clear();
    keys_after(
        PageKey(u128::from(root) + 1),
        [root, u32::MAX],
        ROOT_PAGES,
        out,
    );
    keys_after(out[ROOT_PAGES - 1], [root, branch], BRANCH_PAGES, out);
}

pub fn tree_pages(roots: u32) -> u64 {
    u64::from(roots) * (ROOT_PAGES as u64 + BRANCH_PAGES as u64 * u64::from(BRANCHES))
}

/// Seals `keys[from..]` on a new lease that uses `keys[..from]`.
pub fn write(d: &mut Directory, w: PoolId, keys: &[PageKey], from: usize) {
    let l = d
        .admit(&Admit {
            keys,
            use_pages: from as u32,
            need: KindSet::new(),
            workspace: w,
            new_pages: (keys.len() - from) as u32,
            private: &[],
            accounted: 0,
        })
        .unwrap();
    for &k in &keys[from..] {
        d.seal(l, k, &[]).unwrap();
    }
    d.release(l).unwrap();
}

/// `roots` system prompts of 64 pages, each with `branches` continuations of
/// 256 pages: the first branch extends the prompt's leaf, the others split
/// it and fork.
pub fn build(d: &mut Directory, w: PoolId, roots: u32) -> Duration {
    let mut keys = Vec::with_capacity(ROOT_PAGES + BRANCH_PAGES);
    let mut elapsed = Duration::ZERO;
    for r in 0..roots {
        for b in 0..BRANCHES {
            branch_keys(r, b, &mut keys);
            let t = Instant::now();
            write(d, w, &keys, if b == 0 { 0 } else { ROOT_PAGES });
            elapsed += t.elapsed();
        }
    }
    elapsed
}

pub struct Rng(pub u64);

impl Rng {
    pub fn below(&mut self, n: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 32) as u32) % n
    }
}

#[derive(Default)]
pub struct Latencies(Vec<u64>);

impl Latencies {
    pub fn record<T>(&mut self, f: impl FnOnce() -> T) -> T {
        let t = Instant::now();
        let result = f();
        self.0.push(t.elapsed().as_nanos() as u64);
        result
    }

    pub fn report(&mut self, name: &str, wall: Duration) {
        if self.0.is_empty() {
            println!("{name:<18} {:>10} ops", 0);
            return;
        }
        self.0.sort_unstable();
        let n = self.0.len();
        let elapsed = self.0.iter().sum::<u64>() as f64 * 1e-9;
        let stats = keel_bench::Latency::from_sorted("ns", &self.0, |v| v as f64);
        println!(
            "operation name={:?} {stats} active_ops_per_s={:.0} wall_ops_per_s={:.0}",
            name.trim(),
            n as f64 / elapsed,
            n as f64 / wall.as_secs_f64()
        );
    }
}

pub fn roots(value: &str) -> Result<u32, String> {
    value
        .parse::<u32>()
        .ok()
        .filter(|&n| n > 0 && tree_pages(n) <= u64::from(u32::MAX) / 3)
        .ok_or_else(|| "expected a positive root count within the directory's slot limit".into())
}

/// Measure memory in a clean process without allocator reuse from earlier cases.
pub fn isolated(roots: u32, args: &[&str]) {
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .arg("--bench")
        .args(args)
        .arg("--roots")
        .arg(roots.to_string())
        .status()
        .unwrap();
    assert!(status.success(), "{args:?}");
}
