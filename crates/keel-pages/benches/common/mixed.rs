//! The same admission, lease and reclaim loop drives uniform and hot-root traffic.
use super::*;
use keel_pages::{Error, IndexSize, LeaseId, Locations, PrefixIndex, Reclaim, Ticket};
use std::collections::VecDeque;
use std::hint::black_box;
use std::time::Instant;

const MIX_CORPUS: u32 = 4096;
const MIX_MAX_STEPS: u32 = 1_000_000;
const MIX_LEASES: usize = 128;
const MIX_FINISH_DELAY: u32 = 16;
const MIX_FAIL_DENOM: u32 = 16;
const MIX_QUERY_PCT: u32 = 52;
const MIX_ADMIT_PCT: u32 = 12;
const MIX_SEAL_PCT: u32 = 34;
const MIX_MAINTENANCE_EVERY: u32 = 16;

/// Zipf-distributed salt indices.
struct Zipf(Vec<f64>);

impl Zipf {
    fn new(n: u32, s: f64) -> Zipf {
        let mut cdf = Vec::with_capacity(n as usize);
        let mut sum = 0.0;
        for i in 1..=n {
            sum += 1.0 / f64::from(i).powf(s);
            cdf.push(sum);
        }
        for c in &mut cdf {
            *c /= sum;
        }
        Zipf(cdf)
    }

    fn sample(&self, rng: &mut Rng) -> u32 {
        let u = f64::from(rng.below(1 << 30)) / f64::from(1u32 << 30);
        self.0.partition_point(|&c| c < u).min(self.0.len() - 1) as u32
    }
}

const STEPS_PER_TICK: u32 = 1024;
const TTL_TICKS: u32 = 256;
const SALT_RECORDS: u32 = 64;
const GLOBAL_RECORDS: u32 = 2_000_000;

struct Active {
    id: LeaseId,
    prompt: usize,
    depth: usize,
    remaining: u32,
    prev: PageKey,
    duplicate: bool,
    ready_at: Option<u32>,
    load_failed: bool,
}

#[derive(Default)]
pub struct Traffic {
    pub hot_pct: u32,
    pub salted: bool,
}

pub fn run(roots: u32, Traffic { hot_pct, salted }: Traffic) {
    let pages = tree_pages(roots) as u32;
    let (mut d, w, host) = directory(pages, true);
    let mode = if salted {
        "share"
    } else if hot_pct > 0 {
        "none"
    } else {
        "uniform"
    };
    let host = host.unwrap();
    build(&mut d, w, roots);
    let mut moves = Vec::new();
    let mut tickets = Vec::new();
    let warm_target = pages - (pages / 100).max(512);
    while d.available(w, KV) < warm_target {
        moves.clear();
        let result = d.reclaim(
            &Reclaim {
                pool: w,
                kind: KV,
                target_free: warm_target,
                max_nodes: 256,
            },
            &mut moves,
        );
        assert!(result.moves > 0 && result.blocked.is_none());
        tickets.clear();
        tickets.extend(moves.iter().map(|m| m.ticket));
        tickets.dedup();
        for &ticket in &tickets {
            d.finish(ticket, true).unwrap();
        }
    }

    assert_eq!(d.page_count(), pages as usize);
    let workspace_watermark = d.available(w, KV) - 512;
    let host_watermark = 512;
    let steps = (pages / 10).clamp(4000, MIX_MAX_STEPS);
    let mut rng = Rng(MIX_SEED);
    let zipf = salted.then(|| Zipf::new(SALTS, 1.1));
    let prompt_count = (roots * BRANCHES).min(MIX_CORPUS);
    let mut prompts: Vec<Vec<PageKey>> = (0..prompt_count)
        .map(|i| {
            let index = if prompt_count == roots * BRANCHES {
                i
            } else {
                rng.below(roots * BRANCHES)
            };
            let mut keys = Vec::with_capacity(ROOT_PAGES + BRANCH_PAGES);
            branch_keys(index / BRANCHES, index % BRANCHES, &mut keys);
            keys
        })
        .collect();
    let hot_roots = if hot_pct == 0 {
        0
    } else {
        HOT_ROOTS.min(roots)
    };
    let hot_first = prompts.len();
    for i in 0..hot_roots * BRANCHES {
        let mut keys = Vec::with_capacity(ROOT_PAGES + BRANCH_PAGES);
        branch_keys(i / BRANCHES, i % BRANCHES, &mut keys);
        prompts.push(keys);
    }
    let hot_count = prompts.len() - hot_first;
    let pick = |rng: &mut Rng| {
        if hot_pct != 0 && rng.below(100) < hot_pct {
            hot_first + rng.below(hot_count as u32) as usize
        } else {
            rng.below(prompt_count) as usize
        }
    };
    println!(
        "mixed: seed {MIX_SEED:#x}, {roots} roots, {pages} pages, {prompt_count} prompts, {steps} steps, \
         {MIX_LEASES} leases max, {} workspace / {} host slots used after warmup",
        d.pool_stats(w).used,
        d.pool_stats(host).used
    );
    println!(
        "mixed: query/admit/seal/release {MIX_QUERY_PCT}/{MIX_ADMIT_PCT}/{MIX_SEAL_PCT}/{}%, \
         locate half of hits, 8–64 new pages, 1/4 continue existing branch, \
         finish after {MIX_FINISH_DELAY} steps with 1/{MIX_FAIL_DENOM} failure, \
         check watermarks every {MIX_MAINTENANCE_EVERY} steps (workspace {workspace_watermark}, \
         host {host_watermark})",
        100 - MIX_QUERY_PCT - MIX_ADMIT_PCT - MIX_SEAL_PCT
    );

    if hot_pct != 0 {
        println!(
            "mixed {}: {roots} roots, {pages} pages, {steps} steps, {SALTS} salts (zipf 1.1), \
         {hot_pct}% on {hot_roots} hot roots, trim {SALT_RECORDS} records/salt, \
         sweep to {GLOBAL_RECORDS}, ttl {TTL_TICKS} ticks of {STEPS_PER_TICK} steps",
            mode
        );
    }
    let mut query = Latencies::default();
    let mut query_salt = Latencies::default();
    let mut locate = Latencies::default();
    let mut admit = Latencies::default();
    let mut seal = Latencies::default();
    let mut release = Latencies::default();
    let mut reclaim = Latencies::default();
    let mut host_evict = Latencies::default();
    let mut finish_load = Latencies::default();
    let mut finish_move = Latencies::default();
    let mut trim = Latencies::default();
    let mut sweep = Latencies::default();
    let mut index = PrefixIndex::default();
    let capacity = IndexSize {
        records: SALT_RECORDS,
        pages: u64::MAX,
    };
    let mut observe = Latencies::default();
    let mut active = VecDeque::<Active>::new();
    let mut pending = VecDeque::<(u32, Ticket, bool, bool)>::new();
    let mut locations = Locations::new();
    let (mut exhausted, mut removed, mut trimmed, mut swept) = (0, 0u64, 0u64, 0u64);
    let (mut salt_hit, mut used) = (0u64, 0u64);
    let (mut failed, mut moved, mut max_active) = (0, 0u64, 0);
    let mut peak_records = 0;
    let start = Instant::now();
    for step in 0..steps {
        let before = (step / STEPS_PER_TICK).saturating_sub(TTL_TICKS);
        while pending.front().is_some_and(|&(at, _, _, _)| at == step) {
            let (_, ticket, ok, is_load) = pending.pop_front().unwrap();
            let latencies = if is_load {
                &mut finish_load
            } else {
                &mut finish_move
            };
            latencies.record(|| d.finish(ticket, ok)).unwrap();
            failed += u32::from(!ok);
        }
        let op = rng.below(100);
        if op < MIX_QUERY_PCT {
            let keys = &prompts[pick(&mut rng)];
            let hit = if let Some(zipf) = &zipf
                && rng.below(2) == 0
            {
                let s = salt(zipf.sample(&mut rng));
                query_salt.record(|| {
                    black_box(index.lookup(s, keys, |t| t >= before));
                    d.query(keys, KindSet::new())
                })
            } else {
                query.record(|| d.query(keys, KindSet::new()))
            };
            if hit.usable != 0 && rng.below(2) == 0 {
                black_box(locate.record(|| d.locate(keys, 0..hit.usable, &mut locations)));
            }
        } else if op < MIX_QUERY_PCT + MIX_ADMIT_PCT {
            if active.len() == MIX_LEASES {
                let oldest = active.pop_front().unwrap();
                release.record(|| d.release(oldest.id)).unwrap();
            }
            let prompt = pick(&mut rng);
            let keys = &prompts[prompt];
            let end = 1 + rng.below(keys.len() as u32) as usize;
            let hit = query
                .record(|| d.query(&keys[..end], KindSet::new()))
                .usable;
            let salt = zipf.as_ref().map(|zipf| {
                let salt = salt(zipf.sample(&mut rng));
                trimmed += u64::from(trim.record(|| index.trim(salt, capacity, |_| true)).records);
                salt
            });
            let remaining = 8 + rng.below(57);
            let request = Admit {
                keys,
                use_pages: hit,
                need: KindSet::new(),
                workspace: w,
                new_pages: remaining,
                private: &[],
                accounted: 0,
            };
            let id = match admit.record(|| d.admit(&request)) {
                Ok(id) => id,
                Err(Error::Exhausted { .. }) => {
                    exhausted += 1;
                    continue;
                }
                Err(err) => panic!("mixed admission: {err}"),
            };
            let view = d.lease(id).unwrap();
            if let Some(scope) = salt {
                salt_hit += u64::from(observe.record(|| {
                    index.observe(scope, &keys[..end], step / STEPS_PER_TICK, |t| t >= before)
                }));
            }
            used += end as u64;
            let ready_at = (!view.loads().is_empty()).then_some(step + MIX_FINISH_DELAY);
            if let Some(at) = ready_at {
                let ok = rng.below(MIX_FAIL_DENOM) != 0;
                if let Some(ticket) = view.ticket() {
                    pending.push_back((at, ticket, ok, true));
                }
            }
            active.push_back(Active {
                id,
                prompt,
                depth: hit as usize,
                remaining,
                prev: if hit == 0 {
                    PageKey(u128::MAX)
                } else {
                    keys[hit as usize - 1]
                },
                duplicate: rng.below(4) == 0,
                ready_at,
                load_failed: false,
            });
            max_active = max_active.max(active.len());
        } else if op < MIX_QUERY_PCT + MIX_ADMIT_PCT + MIX_SEAL_PCT {
            let index = rng.below(active.len() as u32 + 1) as usize;
            let mut lease = active.get_mut(index);
            if let Some(l) = lease.as_deref_mut()
                && l.ready_at.is_some_and(|at| at <= step)
            {
                l.ready_at = None;
                l.load_failed = d.lease(l.id).unwrap().load_failed();
            }
            if let Some(l) =
                lease.filter(|l| !l.load_failed && l.ready_at.is_none() && l.remaining != 0)
            {
                let key = if l.duplicate && l.depth != 0 && l.depth < prompts[l.prompt].len() {
                    prompts[l.prompt][l.depth]
                } else {
                    l.duplicate = false;
                    l.prev.next(&[step, u32::MAX, u32::MAX], None)
                };
                seal.record(|| d.seal(l.id, key, &[])).unwrap();
                l.depth += 1;
                l.remaining -= 1;
                l.prev = key;
            }
        } else if let Some(l) = active.pop_front() {
            release.record(|| d.release(l.id)).unwrap();
        }

        if step % MIX_MAINTENANCE_EVERY == 0 {
            if salted {
                let limit = IndexSize {
                    records: GLOBAL_RECORDS,
                    pages: u64::MAX,
                };
                swept += u64::from(
                    sweep
                        .record(|| index.sweep(limit, 16, |t| t >= before))
                        .records,
                );
                peak_records = peak_records.max(index.size().records);
            }
            if d.available(host, KV) < host_watermark {
                let req = Reclaim {
                    pool: host,
                    kind: KV,
                    target_free: host_watermark + 256,
                    max_nodes: 8,
                };
                let result = host_evict.record(|| d.reclaim(&req, &mut moves));
                removed += u64::from(result.pages_removed);
            }
            if d.available(w, KV) < workspace_watermark {
                moves.clear();
                let req = Reclaim {
                    pool: w,
                    kind: KV,
                    target_free: workspace_watermark + 256,
                    max_nodes: 4,
                };
                let result = reclaim.record(|| d.reclaim(&req, &mut moves));
                moved += u64::from(result.moves);
                removed += u64::from(result.pages_removed);
                tickets.clear();
                tickets.extend(moves.iter().map(|m| m.ticket));
                tickets.dedup();
                for &ticket in &tickets {
                    let ok = rng.below(MIX_FAIL_DENOM) != 0;
                    pending.push_back((step + MIX_FINISH_DELAY, ticket, ok, false));
                }
            }
        }
    }
    while let Some(l) = active.pop_front() {
        release.record(|| d.release(l.id)).unwrap();
    }
    while let Some((_, ticket, ok, is_load)) = pending.pop_front() {
        let latencies = if is_load {
            &mut finish_load
        } else {
            &mut finish_move
        };
        latencies.record(|| d.finish(ticket, ok)).unwrap();
        failed += u32::from(!ok);
    }
    let wall = start.elapsed();
    let mut measurements = [
        ("query", query),
        ("query_salt", query_salt),
        ("observe", observe),
        ("locate", locate),
        ("admit", admit),
        ("seal", seal),
        ("release", release),
        ("reclaim workspace", reclaim),
        ("reclaim host", host_evict),
        ("finish load", finish_load),
        ("finish move", finish_move),
        ("trim_salt", trim),
        ("sweep_salts", sweep),
    ];
    let ops: usize = measurements.iter().map(|(_, l)| l.0.len()).sum();
    println!(
        "mixed {}: {ops} directory calls in {:.3} s, {:.3} Mop/s",
        mode,
        wall.as_secs_f64(),
        ops as f64 / wall.as_secs_f64() / 1e6
    );
    for (name, latencies) in &mut measurements {
        if !latencies.0.is_empty() {
            latencies.report(name, wall);
        }
    }
    println!(
        "mixed: {max_active} peak leases, {exhausted} exhausted admits, {failed} failed tickets, \
         {moved} moves planned, {removed} pages removed by reclaim, {} pages left",
        d.page_count()
    );
    if hot_pct == 0 {
        return;
    }
    let totals = index.size();
    println!(
        "mixed {}: {exhausted} exhausted, {removed} pages removed, salt hit {salt_hit} of \
         {used} prompt pages, {trimmed} trimmed, {swept} swept, peak {peak_records} records, \
         end {} salts / {} records / {} indexed pages, index active {:.1} MiB, allocated {:.1} MiB",
        mode,
        index.scope_count(),
        totals.records,
        totals.pages,
        index.active_bytes() as f64 / (1 << 20) as f64,
        index.memory() as f64 / (1 << 20) as f64
    );
}
