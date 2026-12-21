//! Synthetic external waits followed by independent CPU tasks. Pin each comparison to
//! the same set of physical cores. No disk, network, tokenization or GPU work is involved.
use std::hint::black_box;
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use keel_multithread::{LaneConfig, Pool, PoolConfig};

const COMPUTE: usize = 4;
const DELAY: Duration = Duration::from_millis(10);

fn run(threads: usize, parallelism: usize, waits: usize, declared: bool, args: &Args) {
    let pool = Pool::with_parallelism(
        PoolConfig {
            threads,
            lanes: vec![LaneConfig::new("work")],
            ..Default::default()
        },
        parallelism,
    )
    .unwrap();
    let group = pool.group(&pool.lanes()[0]);
    let bytes = Arc::new(vec![123u8; 512 * 1024]);
    let mut latencies = Vec::with_capacity(args.samples);
    for round in 0..args.warmup + args.samples {
        let gate = Arc::new(Barrier::new(waits + 1));
        let pending = group.spawn_batch(0..waits, {
            let gate = gate.clone();
            move |_| {
                gate.wait();
                if declared {
                    keel_multithread::blocking(|| std::thread::sleep(DELAY));
                } else {
                    std::thread::sleep(DELAY);
                }
            }
        });
        gate.wait();
        let start = Instant::now();
        let bytes = bytes.clone();
        let jobs = group.spawn_batch(0..COMPUTE, move |_| {
            black_box(blake3::hash(&bytes));
            start.elapsed()
        });
        let done = jobs.join().unwrap().into_iter().max().unwrap();
        pending.join().unwrap();
        if round >= args.warmup {
            latencies.push(done.as_secs_f64() * 1e6);
        }
    }
    let stats = keel_bench::Latency::measure("us", &mut latencies);
    println!(
        "last_cpu_done threads={threads} parallelism={parallelism} waits={waits} declared={declared} {stats}"
    );
}

/// CPU completion latency under ordinary and declared blocking waits.
#[derive(clap::Parser)]
struct Args {
    #[arg(long, default_value_t = 100, value_parser = keel_bench::count)]
    samples: usize,
    #[arg(long, default_value_t = 5)]
    warmup: usize,
}

fn main() {
    let args: Args = keel_bench::parse(env!("CARGO_CRATE_NAME"));
    for waits in [0, COMPUTE] {
        for (threads, parallelism) in [
            (COMPUTE, COMPUTE),
            (COMPUTE * 2, COMPUTE * 2),
            (COMPUTE * 2, COMPUTE),
        ] {
            run(threads, parallelism, waits, false, &args);
            if waits != 0 && threads > parallelism {
                run(threads, parallelism, waits, true, &args);
            }
        }
    }
}
