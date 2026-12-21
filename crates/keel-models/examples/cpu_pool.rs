//! Bounded, model-weight-free sizing run for one node's serving lanes.
use std::{
    error::Error,
    hint::black_box,
    path::PathBuf,
    sync::{Arc, mpsc},
    thread,
    time::{Duration, Instant},
};

use clap::Parser;
use keel_bench::{count, quantile};
use keel_constraints::schema::{compile_local_schema, valid};
use keel_media::{Detail, Fit, Format, MediaId, MediaItem, Transform, VisionPlan, prepare_rgb8};
use keel_multithread::{Pool, Shutdown};
use keel_node::execution::Execution;
use keel_runtime::affinity::{CpuSet, CpuTopology, apply_current_thread_affinity};
use keel_tokenize::Tokenizer;
use serde_json::{Value, json};

#[derive(Parser)]
struct Args {
    /// Model directory containing tokenizer.json.
    #[arg(long, env = "KEEL_MODEL_DIR")]
    model: PathBuf,
    #[arg(long, value_delimiter = ',', default_value = "16,24,32", value_parser = count)]
    threads: Vec<usize>,
    /// Logical CPUs, in full SMT pairs.
    #[arg(long, default_value = "48", value_parser = count)]
    cpus: usize,
    #[arg(long, default_value = "4", value_parser = count)]
    compilers: usize,
    #[arg(long, default_value = "3", value_parser = count)]
    rounds: usize,
    #[arg(long, default_value = "4096", value_parser = count)]
    requests: usize,
    #[arg(long, default_value = "96", value_parser = count)]
    inflight: usize,
}

/// Balance pairs across NUMA nodes without claiming CPUs outside this process.
fn paired_cpus(topo: &CpuTopology, n: usize) -> Result<CpuSet, &'static str> {
    if !n.is_multiple_of(2) || n > topo.total_cpus() {
        return Err("choose an even --cpus within the process affinity");
    }
    let mut by_node: Vec<_> = topo
        .numa_nodes()
        .iter()
        .map(|&node| {
            topo.cores_on_numa(node)
                .iter()
                .rev()
                .filter(|pair| pair.len() == 2)
        })
        .collect();
    let mut cpus = Vec::new();
    while cpus.len() < n {
        let before = cpus.len();
        for group in &mut by_node {
            if let Some(pair) = group.next() {
                cpus.extend_from_slice(pair);
                if cpus.len() == n {
                    break;
                }
            }
        }
        if cpus.len() == before {
            return Err("not enough two-way SMT cores");
        }
    }
    Ok(CpuSet::new(cpus))
}

fn image() -> MediaItem {
    // A row-aligned uncompressed 24-bit BMP keeps fixture generation out of the sample.
    let side = 512_u32;
    let mut data = vec![0; 54];
    for (at, word) in [
        (2, 54 + 3 * side * side),
        (10, 54),
        (14, 40),
        (18, side),
        (22, side),
    ] {
        data[at..at + 4].copy_from_slice(&word.to_le_bytes());
    }
    data[0..2].copy_from_slice(b"BM");
    data[26] = 1;
    data[28] = 24;
    data.extend((0..3 * side * side).map(|i| i.wrapping_mul(37) as u8));
    MediaItem {
        id: MediaId::new(&data, Detail::Auto),
        bytes: data.into(),
        format: Format::Bmp,
        size: (side, side),
        orientation: 1,
        position: None,
        plan: VisionPlan {
            tokens: 256,
            grid: (16, 16),
            transform: Transform {
                pre_max_side: None,
                target: (384, 384),
                fit: Fit::Stretch,
            },
        },
    }
}

struct Fixture {
    tokenizer: Tokenizer,
    inputs: Vec<(String, usize)>,
    reply: Vec<u32>,
    media: MediaItem,
    schema: Value,
}

impl Fixture {
    fn new(args: &Args) -> Result<Self, Box<dyn Error>> {
        let tokenizer =
            Tokenizer::from_json(&std::fs::read_to_string(args.model.join("tokenizer.json"))?)?;
        let mut inputs = Vec::new();
        for i in 0..32 {
            let mut text = String::new();
            for j in 0..[32, 128, 256, 512][i % 4] {
                use std::fmt::Write;
                writeln!(
                    text,
                    "Batch {i} row {j} = {}. Return numeric fields as JSON.",
                    (i + 1) * j
                )?;
            }
            let count = tokenizer.encode(&text)?.len();
            inputs.push((text, count));
        }
        let reply = tokenizer.encode("Status green. All checks complete.")?;
        let fields: serde_json::Map<_, _> = (0..64)
            .map(|i| {
                (
                    format!("field{i}"),
                    json!({"type":"integer","minimum":i,"maximum":100}),
                )
            })
            .collect();
        Ok(Self {
            tokenizer,
            inputs,
            reply,
            media: image(),
            schema: json!({"type":"object","properties":fields}),
        })
    }

    fn prepare(&self, i: usize) -> usize {
        let (text, n) = &self.inputs[(i / 16 + i) % self.inputs.len()];
        let ids = self.tokenizer.encode(text).unwrap();
        assert_eq!(ids.len(), *n);
        black_box(ids);
        *n
    }

    fn compile(&self) {
        let schema = compile_local_schema(&self.schema).unwrap();
        assert!(valid(&schema, &json!({"field1":80})));
        assert!(!valid(&schema, &json!({"field1":0})));
    }
}

// Measure the whole process, including external-permit owners and the driver.
fn cpu_seconds() -> f64 {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: clock_gettime writes one complete timespec on success.
    assert_eq!(
        unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut time) },
        0
    );
    time.tv_sec as f64 + time.tv_nsec as f64 / 1e9
}

fn distribution(mut samples: Vec<Duration>) -> Value {
    samples.sort_unstable();
    let us = |p| quantile(&samples, p).as_secs_f64() * 1e6;
    json!({"n":samples.len(),"p50":us(500),"p95":us(950),"p99":us(990),"max":us(1000)})
}

enum Job {
    Text,
    Media,
    Compile,
}
struct Completion {
    kind: Job,
    wait: Duration,
    elapsed: Duration,
    tokens: usize,
}

fn sample(args: &Args, fixture: &Arc<Fixture>, pool: &Pool, requests: usize) -> Value {
    let prep = pool.group(&pool.lane("preprocess").unwrap());
    let media = pool.group(&pool.lane("media").unwrap());
    let stream = pool.group(&pool.lane("stream").unwrap());
    let (send, recv) = mpsc::channel();
    let (stop, stopped) = mpsc::channel();
    let mut waits = [Vec::new(), Vec::new(), Vec::new()];
    let mut lats = Vec::new();
    let mut tokens = 0;
    let (elapsed, cpu, probes) = thread::scope(|scope| {
        let mut compilers = Vec::new();
        for _ in 0..args.compilers {
            let (tx, rx) = mpsc::channel::<Instant>();
            compilers.push(tx);
            let report = send.clone();
            scope.spawn(move || {
                for submitted in rx {
                    let permit = pool
                        .acquire_external(submitted + Duration::from_secs(10), || false)
                        .expect("compiler permit deadline");
                    let wait = submitted.elapsed();
                    fixture.compile();
                    drop(permit);
                    report
                        .send(Completion {
                            kind: Job::Compile,
                            wait,
                            elapsed: submitted.elapsed(),
                            tokens: 0,
                        })
                        .unwrap();
                }
            });
        }
        // Drive output at fixed cadence even while the closed-loop input queue stalls.
        let probe = scope.spawn(move || {
            let mut handles = Vec::new();
            let mut due = Instant::now();
            loop {
                let sent = Instant::now();
                let f = fixture.clone();
                handles.push(stream.spawn(move || {
                    let wait = sent.elapsed();
                    assert_eq!(
                        f.tokenizer.decode(&f.reply).unwrap(),
                        "Status green. All checks complete."
                    );
                    (wait, due.elapsed())
                }));
                due += Duration::from_millis(1);
                assert!(
                    handles.len() < 300_000,
                    "probe duration exceeded five minutes"
                );
                if !matches!(
                    stopped.recv_timeout(due.saturating_duration_since(Instant::now())),
                    Err(mpsc::RecvTimeoutError::Timeout)
                ) {
                    break;
                }
            }
            handles
                .into_iter()
                .map(|t| t.join().unwrap())
                .unzip::<_, _, Vec<_>, Vec<_>>()
        });
        let cpu0 = cpu_seconds();
        let start = Instant::now();
        let mut sent = 0;
        for received in 0..requests {
            while sent < requests && sent - received < args.inflight {
                let i = sent;
                sent += 1;
                let now = Instant::now();
                if i % 8 == 0 {
                    compilers[(i / 8) % args.compilers].send(now).unwrap();
                    continue;
                }
                let f = fixture.clone();
                let report = send.clone();
                let image = i % 16 == 1;
                let group = if image { &media } else { &prep };
                group
                    .spawn(move || {
                        let wait = now.elapsed();
                        let (kind, tokens) = if image {
                            let rgb = prepare_rgb8(&f.media).unwrap();
                            assert_eq!(rgb.pixels.len(), 384 * 384 * 3);
                            (Job::Media, 0)
                        } else {
                            (Job::Text, f.prepare(i))
                        };
                        report
                            .send(Completion {
                                kind,
                                wait,
                                elapsed: now.elapsed(),
                                tokens,
                            })
                            .unwrap();
                    })
                    .detach();
            }
            let done = recv
                .recv_timeout(Duration::from_secs(15))
                .expect("pool stopped making progress");
            tokens += done.tokens;
            waits[done.kind as usize].push(done.wait);
            lats.push(done.elapsed);
        }
        let elapsed = start.elapsed().as_secs_f64();
        let cpu = cpu_seconds() - cpu0;
        stop.send(()).unwrap();
        drop(compilers);
        (elapsed, cpu, probe.join().unwrap())
    });
    let [text, media, compile] = waits;
    json!({"requests":requests,"tokens":tokens,"inflight":args.inflight,
        "wall_s":elapsed,"cpu_cores":cpu/elapsed,"jobs_s":requests as f64/elapsed,
        "tokens_s":tokens as f64/elapsed,"job_us":distribution(lats),
        "text_wait_us":distribution(text),"media_wait_us":distribution(media),
        "compile_wait_us":distribution(compile),"stream_wait_us":distribution(probes.0),
        "stream_due_to_done_us":distribution(probes.1)})
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    if args.requests < 16
        || args.requests > 1_000_000
        || args.inflight > 4096
        || args.compilers > 64
        || args.threads.iter().any(|n| *n < 2 || *n > args.cpus)
    {
        return Err(
            "use 16..=1000000 jobs, <=4096 inflight, <=64 compilers, 2..=cpus workers".into(),
        );
    }
    let cpus = paired_cpus(&CpuTopology::from_sysfs()?, args.cpus)?;
    apply_current_thread_affinity(&cpus)?;
    let f = Arc::new(Fixture::new(&args)?);
    let mut order = args.threads.clone();
    for round in 1..=args.rounds {
        for &threads in &order {
            let pool = Execution::with_affinity_sets(
                vec![],
                threads,
                Default::default(),
                vec![],
                None,
                &cpus,
                &cpus,
            )?
            .pool(true)?;
            sample(&args, &f, &pool, args.inflight.max(128));
            let mut result = sample(&args, &f, &pool, args.requests);
            result["round"] = json!(round);
            result["threads"] = json!(threads);
            result["compilers"] = json!(args.compilers);
            result["cpus"] = json!(cpus.to_cpulist_string());
            println!("{result}");
            pool.shutdown(Shutdown::Drain);
        }
        order.rotate_left(1);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_subset_uses_full_pairs_on_both_nodes() {
        let topo = CpuTopology::from_cpulists(
            "0-6",
            &[(0, "0-3"), (1, "4-7")],
            &[(0, 1), (2, 3), (4, 5), (6, 7)],
        )
        .unwrap();
        let selected = paired_cpus(&topo, 4).unwrap();
        assert_eq!(selected.as_slice(), &[2, 3, 4, 5]);
        assert!(paired_cpus(&topo, 7).is_err());
        assert!(paired_cpus(&topo, 8).is_err());
    }

    #[test]
    fn synthetic_image_reaches_the_raster_lane() {
        let result = prepare_rgb8(&image()).unwrap();
        assert_eq!(result.size, (384, 384));
        assert_eq!(result.pixels.len(), 384 * 384 * 3);
        assert!(result.pixels.iter().any(|&b| b != 0));
    }
}
