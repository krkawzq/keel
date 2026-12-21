use std::hint::black_box;
use std::time::{Duration, Instant};

use keel_multithread::{Group, LaneConfig, Pool, PoolConfig};
use rayon::prelude::*;

const EMPTY_JOBS: u32 = 20_000;
const SMALL_JOBS: usize = 100_000;
const CHUNK_BYTES: usize = 256 * 1024;
const CHUNKS: usize = 128;
/// Spawn/join latency, small-job throughput and scoped BLAKE3 versus Rayon.
#[derive(clap::Parser)]
struct Args {
    #[arg(long, default_value_t = 32, value_parser = keel_bench::count)]
    threads: usize,
    #[arg(long, default_value_t = 5, value_parser = keel_bench::count)]
    samples: usize,
    /// Paired hash measurements with alternating execution order.
    #[arg(long, default_value_t = 9, value_parser = keel_bench::count)]
    rounds: usize,
}

fn pool(threads: usize) -> Pool {
    Pool::new(PoolConfig {
        threads,
        lanes: vec![LaneConfig::new("request")],
        ..PoolConfig::default()
    })
    .unwrap()
}

fn empty(group: &Group, jobs: u32) -> Duration {
    let start = Instant::now();
    for _ in 0..jobs {
        group.spawn(|| ()).join().unwrap();
    }
    start.elapsed() / jobs
}

fn small(groups: &[Group]) -> Duration {
    let start = Instant::now();
    let tasks: Vec<_> = (0..SMALL_JOBS)
        .map(|n| groups[n % groups.len()].spawn(move || black_box(n).wrapping_mul(3)))
        .collect();
    let checksum: usize = tasks.into_iter().map(|task| task.join().unwrap()).sum();
    assert_eq!(checksum, (0..SMALL_JOBS).map(|n| n * 3).sum::<usize>());
    start.elapsed()
}

fn hash_with_scope(group: &Group, input: &[u8], output: &mut [blake3::Hash]) -> Duration {
    let start = Instant::now();
    group.scope(|scope| {
        for (chunk, hash) in input.chunks(CHUNK_BYTES).zip(output) {
            scope.spawn(move || *hash = blake3::hash(chunk));
        }
    });
    start.elapsed()
}

fn hash_with_rayon(
    pool: &rayon::ThreadPool,
    input: &[u8],
    output: &mut [blake3::Hash],
) -> Duration {
    let start = Instant::now();
    pool.install(|| {
        input
            .par_chunks(CHUNK_BYTES)
            .zip(output)
            .for_each(|(chunk, hash)| {
                *hash = blake3::hash(chunk);
            });
    });
    start.elapsed()
}

fn summary(samples: &mut [Duration]) -> keel_bench::Latency {
    samples.sort_unstable();
    keel_bench::Latency::from_sorted("us", samples, |d| d.as_secs_f64() * 1e6)
}

fn main() {
    let Args {
        threads,
        samples: count,
        rounds,
    } = keel_bench::parse(env!("CARGO_CRATE_NAME"));
    let available = std::thread::available_parallelism().unwrap();
    println!("available CPUs: {available}");

    {
        let workers = pool(1);
        let group = workers.group(&workers.lanes()[0]);
        black_box(empty(&group, 1_000));
        let mut samples = (0..count)
            .map(|_| empty(&group, EMPTY_JOBS))
            .collect::<Vec<_>>();
        println!(
            "spawn_join threads=1 jobs={EMPTY_JOBS} {}",
            summary(&mut samples)
        );
    }

    let workers = pool(threads);
    let groups: Vec<_> = (0..threads)
        .map(|_| workers.group(&workers.lanes()[0]))
        .collect();
    black_box(small(&groups));
    let mut samples = (0..count).map(|_| small(&groups)).collect::<Vec<_>>();
    let stats = summary(&mut samples);
    println!(
        "small_jobs threads={threads} jobs={SMALL_JOBS} producers=1 {stats} jobs_per_s={:.0}",
        SMALL_JOBS as f64 * 1e6 / stats.p50
    );

    let rayon = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    let input: Vec<_> = (0..CHUNK_BYTES * CHUNKS)
        .map(|i| (i ^ (i >> 16)) as u8)
        .collect();
    let mut scoped = vec![blake3::Hash::from_bytes([0; 32]); CHUNKS];
    let mut parallel = scoped.clone();
    black_box(hash_with_scope(&groups[0], &input, &mut scoped));
    black_box(hash_with_rayon(&rayon, &input, &mut parallel));
    assert_eq!(scoped, parallel);
    let mut scope_times = Vec::with_capacity(rounds);
    let mut rayon_times = Vec::with_capacity(rounds);
    for repeat in 0..rounds {
        if repeat % 2 == 0 {
            scope_times.push(hash_with_scope(&groups[0], &input, &mut scoped));
            rayon_times.push(hash_with_rayon(&rayon, &input, &mut parallel));
        } else {
            rayon_times.push(hash_with_rayon(&rayon, &input, &mut parallel));
            scope_times.push(hash_with_scope(&groups[0], &input, &mut scoped));
        }
        assert_eq!(scoped, parallel);
    }
    let scope = summary(&mut scope_times);
    let rayon = summary(&mut rayon_times);
    for (executor, stats) in [("scope", &scope), ("rayon", &rayon)] {
        println!(
            "blake3 executor={executor} threads={threads} chunks={CHUNKS} chunk_bytes={CHUNK_BYTES} {stats}"
        );
    }
    println!("blake3 scope_over_rayon={:.3}", scope.p50 / rayon.p50);
}
