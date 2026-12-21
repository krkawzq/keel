//! Per-request completion time of chunked fork-join requests (tokenization-like) under the
//! lane scheduler and under round-robin between groups, both on the same execution layer.
//!
//! A request has N chunks of 250µs. In the pipeline shape it is one task (100µs of work, a scope
//! over the chunks, 50µs of work), as the front end runs tokenization; in the fan-out shape the
//! submitter spawns the chunks directly.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use keel_multithread::{
    Group, Help, Job, JobKey, LaneConfig, LaneScheduler, LaneStats, Pool, PoolConfig, PoolError,
    PoolStats, Schedule,
};

const CHUNK: Duration = Duration::from_micros(250);
const PRE: Duration = Duration::from_micros(100);
const POST: Duration = Duration::from_micros(50);

/// One queue per group; idle workers take one task from each group with work in turn.
#[derive(Default)]
struct RoundRobin {
    queues: HashMap<u64, VecDeque<Job>>,
    ring: VecDeque<u64>,
    nested: Vec<Vec<bool>>,
    threads: usize,
    busy: usize,
}

impl RoundRobin {
    fn pop(&mut self, group: u64, key: Option<JobKey>) -> Option<Job> {
        let queue = self.queues.get_mut(&group)?;
        let index = match key {
            Some(key) => queue.iter().position(|job| job.key().id == key.id)?,
            None => 0,
        };
        let job = queue.remove(index)?;
        if queue.is_empty() {
            self.queues.remove(&group);
            self.ring.retain(|&id| id != group);
        }
        Some(job)
    }
}

impl Schedule for RoundRobin {
    fn lanes(&self) -> Vec<Arc<str>> {
        vec!["request".into()]
    }

    fn init(&mut self, threads: usize) -> Result<(), PoolError> {
        self.threads = threads;
        self.nested = vec![Vec::new(); threads];
        Ok(())
    }

    fn push(&mut self, job: Job, _: Instant) -> bool {
        let group = job.key().group;
        let queue = self.queues.entry(group).or_default();
        if queue.is_empty() {
            self.ring.push_back(group);
        }
        queue.push_back(job);
        self.runnable()
    }

    fn next(&mut self, worker: usize, _: Instant) -> Option<Job> {
        let group = self.ring.pop_front()?;
        let queue = self.queues.get_mut(&group).unwrap();
        let job = queue.pop_front().unwrap();
        if queue.is_empty() {
            self.queues.remove(&group);
        } else {
            self.ring.push_back(group);
        }
        self.busy += 1;
        self.nested[worker].push(false);
        Some(job)
    }

    fn runnable(&self) -> bool {
        self.busy < self.threads && !self.ring.is_empty()
    }

    fn help(&mut self, worker: usize, want: Help, _: Instant) -> Option<Job> {
        let job = want
            .job
            .and_then(|key| self.pop(key.group, Some(key)))
            .or_else(|| self.pop(want.group, None))?;
        self.nested[worker].push(true);
        Some(job)
    }

    fn finish(&mut self, worker: usize, _: Instant) {
        if !self.nested[worker].pop().unwrap() {
            self.busy -= 1;
        }
    }

    fn remove(&mut self, key: JobKey, _: Instant) -> Option<Job> {
        self.pop(key.group, Some(key))
    }

    fn remove_group(&mut self, group: u64, out: &mut Vec<Job>) {
        if let Some(queue) = self.queues.remove(&group) {
            self.ring.retain(|&id| id != group);
            out.extend(queue);
        }
    }

    fn remove_all(&mut self, out: &mut Vec<Job>) {
        self.ring.clear();
        out.extend(self.queues.drain().flat_map(|(_, queue)| queue));
    }

    fn is_empty(&self) -> bool {
        self.queues.is_empty()
    }

    fn stats(&self, _: Instant, out: &mut PoolStats) {
        out.busy = self.busy;
        out.active_groups = self.queues.len();
        out.lanes = vec![LaneStats {
            name: "request".into(),
            queued: self.queues.values().map(VecDeque::len).sum(),
            running: 0,
            completed: 0,
            run_time: Duration::ZERO,
            wait_p50: Duration::ZERO,
            wait_p99: Duration::ZERO,
            long_tasks: 0,
            share: 0.0,
        }];
    }
}

#[derive(Clone, Copy, Debug)]
enum Policy {
    RoundRobin,
    Lanes,
    LanesCapped,
    LanesLend,
    CappedLend,
}

fn build(policy: Policy, threads: usize, cpus: &Option<Vec<usize>>) -> Pool {
    let config = PoolConfig {
        threads,
        cpus: cpus.clone(),
        ..PoolConfig::default()
    };
    let lane = LaneConfig {
        aging: Duration::from_millis(50),
        group_parallel: matches!(policy, Policy::LanesCapped | Policy::CappedLend)
            .then_some(threads / 2),
        ..LaneConfig::new("request")
    };
    let schedule: Box<dyn Schedule> = match policy {
        Policy::RoundRobin => Box::<RoundRobin>::default(),
        _ => Box::new(
            LaneScheduler::new(vec![lane])
                .unwrap()
                .lend_waiting_workers(matches!(policy, Policy::LanesLend | Policy::CappedLend)),
        ),
    };
    Pool::with_schedule(config, schedule).unwrap()
}

fn spin(duration: Duration) {
    let start = Instant::now();
    while start.elapsed() < duration {
        std::hint::spin_loop();
    }
}

/// xorshift64*, enough for a reproducible workload.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn range(&mut self, low: usize, high: usize) -> usize {
        low + (self.next() * (high - low + 1) as f64) as usize
    }

    /// `Some(n)`: every request has n chunks. `None`: mostly small requests, some medium, a
    /// few large.
    fn chunks(&mut self, uniform: Option<usize>) -> usize {
        if let Some(chunks) = uniform {
            return chunks;
        }
        match self.next() {
            u if u < 0.6 => self.range(2, 8),
            u if u < 0.9 => self.range(16, 48),
            _ => self.range(128, 256),
        }
    }
}

struct Request {
    at: Duration,
    chunks: usize,
}

fn burst(count: usize, uniform: Option<usize>, seed: u64) -> Vec<Request> {
    let mut rng = Rng(seed);
    (0..count)
        .map(|_| Request {
            at: Duration::ZERO,
            chunks: rng.chunks(uniform),
        })
        .collect()
}

fn poisson(
    count: usize,
    uniform: Option<usize>,
    threads: usize,
    load: f64,
    seed: u64,
) -> Vec<Request> {
    let mut rng = Rng(seed);
    let requests: Vec<_> = (0..count).map(|_| rng.chunks(uniform)).collect();
    let work: f64 = requests
        .iter()
        .map(|&chunks| (CHUNK * chunks as u32 + PRE + POST).as_secs_f64())
        .sum::<f64>()
        / count as f64;
    let mean_gap = work / (threads as f64 * load);
    let mut at = 0.0;
    requests
        .into_iter()
        .map(|chunks| {
            at += -mean_gap * (1.0 - rng.next()).ln();
            Request {
                at: Duration::from_secs_f64(at),
                chunks,
            }
        })
        .collect()
}

/// How a request reaches the pool.
#[derive(Clone, Copy, Debug)]
enum Shape {
    /// One pipeline task that fans its chunks out with a scope and helps run them.
    Pipeline,
    /// The submitter spawns every chunk itself; the request ends with its last chunk.
    FanOut,
}

/// Completion time of each request, in arrival order.
fn run(pool: &Pool, requests: &[Request], shape: Shape) -> Vec<Duration> {
    let lane = pool.lanes()[0].clone();
    let start = Instant::now();
    let tasks: Vec<_> = requests
        .iter()
        .map(|request| {
            let arrival = start + request.at;
            if let Some(wait) = arrival.checked_duration_since(Instant::now()) {
                std::thread::sleep(wait);
            }
            let chunks = request.chunks;
            let arrived = Instant::now();
            let group = pool.group(&lane);
            let tasks: Vec<_> = match shape {
                Shape::Pipeline => vec![group.spawn(move || {
                    spin(PRE);
                    Group::current().unwrap().scope(|scope| {
                        for _ in 0..chunks {
                            scope.spawn(|| spin(CHUNK));
                        }
                    });
                    spin(POST);
                    Instant::now()
                })],
                Shape::FanOut => (0..chunks)
                    .map(|_| {
                        group.spawn(|| {
                            spin(CHUNK);
                            Instant::now()
                        })
                    })
                    .collect(),
            };
            (arrived, tasks)
        })
        .collect();
    tasks
        .into_iter()
        .map(|(arrived, tasks)| {
            let done = tasks.into_iter().map(|task| task.join().unwrap()).max();
            done.unwrap() - arrived
        })
        .collect()
}

/// Compare lane scheduling and round-robin policies on burst and Poisson traffic.
#[derive(clap::Parser)]
struct Args {
    /// One additional core is reserved for the driver.
    #[arg(long, default_value_t = 8, value_parser = keel_bench::count)]
    threads: usize,
    /// Rotate policy order each round and pool the samples.
    #[arg(long, default_value_t = 5, value_parser = keel_bench::count)]
    rounds: usize,
}

fn main() {
    let Args { threads, rounds } = keel_bench::parse(env!("CARGO_CRATE_NAME"));
    // The driver keeps the first allowed CPU; workers share the next `threads` CPUs.
    let allowed = allowed_cpus();
    assert!(allowed.len() > threads, "need threads + 1 CPUs");
    pin_current(allowed[0]);
    let cpus = Some(allowed[1..=threads].to_vec());
    println!("threads {threads}, cpus {cpus:?}, rounds {rounds}");
    let policies = [
        Policy::RoundRobin,
        Policy::Lanes,
        Policy::LanesCapped,
        Policy::LanesLend,
        Policy::CappedLend,
    ];
    let scenarios = [
        ("mixed sizes, burst 32", burst(32, None, 7)),
        (
            "mixed sizes, poisson 400 @0.8",
            poisson(400, None, threads, 0.8, 11),
        ),
        ("32 chunks each, burst 32", burst(32, Some(32), 7)),
        (
            "32 chunks each, poisson 400 @0.8",
            poisson(400, Some(32), threads, 0.8, 11),
        ),
    ];
    for shape in [Shape::Pipeline, Shape::FanOut] {
        for (name, requests) in &scenarios {
            let mut samples: Vec<Vec<Duration>> = vec![Vec::new(); policies.len()];
            for round in 0..rounds {
                for offset in 0..policies.len() {
                    // Rotate the policy order between rounds.
                    let index = (round + offset) % policies.len();
                    let pool = build(policies[index], threads, &cpus);
                    samples[index].extend(run(&pool, requests, shape));
                }
            }
            for (policy, mut durations) in policies.iter().zip(samples) {
                durations.sort_unstable();
                let stats =
                    keel_bench::Latency::from_sorted("ms", &durations, |d| d.as_secs_f64() * 1e3);
                println!("request shape={shape:?} scenario={name:?} policy={policy:?} {stats}");
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn allowed_cpus() -> Vec<usize> {
    // SAFETY: the buffer has the size and alignment of a Linux cpu_set_t.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        assert_eq!(
            libc::sched_getaffinity(0, std::mem::size_of_val(&set), &mut set),
            0
        );
        (0..libc::CPU_SETSIZE as usize)
            .filter(|&cpu| libc::CPU_ISSET(cpu, &set))
            .collect()
    }
}

#[cfg(target_os = "linux")]
fn pin_current(cpu: usize) {
    // SAFETY: the mask is a zeroed cpu_set_t with one valid CPU index set.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpu, &mut set);
        assert_eq!(
            libc::sched_setaffinity(0, std::mem::size_of_val(&set), &set),
            0
        );
    }
}

#[cfg(not(target_os = "linux"))]
fn pin_current(_: usize) {}

#[cfg(not(target_os = "linux"))]
fn allowed_cpus() -> Vec<usize> {
    (0..std::thread::available_parallelism().map_or(1, usize::from)).collect()
}
