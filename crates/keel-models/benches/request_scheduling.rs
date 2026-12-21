//! Request-lane scheduling under mixed load, with a bundled model checkpoint.
//!
//! Each request converts, renders and tokenizes a Chat Completions body. Small requests are
//! ~4 KiB multi-turn conversations whose history is cached; large ones are 1 MB and 3.4 MB
//! bodies tokenized against an empty cache. Arrivals are Poisson at a target load.
//!
//! Schemes:
//! - `old`: the whole request is one task; tokenization waits for its units inside it.
//!   Creation order, `group_parallel` = threads / 2, aging 50 ms.
//! - `fifo`: every pass is its own task (front, plan, unit batch, assemble). A pass submits
//!   its successor from the worker; planning assembles directly when it encoded everything.
//!   Creation order, `group_parallel` = threads / 2, aging 50 ms.
//! - `s<k>`: passes as in `fifo`, groups ordered by `Service { stretch: k }`, no aging.
//! - a `-async` suffix (`fifo-async`, `s4-async`): the async side submits every pass after
//!   awaiting the previous one.
//! - a `w<n>` suffix (`s4w14`): the encoding units go in waves of n, each submitted when the
//!   previous wave completes, so every wave is keyed with the service used so far.
//! - an `e` after the stretch (`s4e`): the unit batch is submitted with an estimate of its
//!   worker time, the units' bytes times the calibrated encoding cost per KiB.
//!
//! Modes (`MIX_MODE`):
//! - `calibrate`: CPU time and latency of each class alone, and the encoding cost per KiB.
//! - `solo`: one request at a time, one task versus passes, plus the cost of a pass hop.
//! - `mixed`: Poisson arrivals, interleaved over the schemes in `MIX_SCHEMES` in short
//!   segments (see [`mixed`]).
//!
use std::{
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use keel_media::{Fetched, Limits, MediaItem, media_pass};
use keel_models::deepseek_v41::{DeepseekV41, Policy};
use keel_multithread::{Batch, Group, GroupOrder, LaneConfig, Pool, PoolConfig};
use keel_protocol::{Surface, convert};
use keel_render::{Model, Rendered};
use keel_tokenize::{
    ChunkStore, Encoded, Inflight, MapStore, Parts, Plan, assemble, encode_unit, plan, tokenize,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    Small,
    Mid,
    Large,
}

impl Class {
    const ALL: [Self; 3] = [Self::Small, Self::Mid, Self::Large];

    fn name(self) -> &'static str {
        match self {
            Self::Small => "small",
            Self::Mid => "1MB",
            Self::Large => "3.4MB",
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Scheme {
    Old,
    /// Passes; `chained` and `wave` as in [`passes`].
    Fifo {
        chained: bool,
        wave: usize,
    },
    Service {
        stretch: f32,
        estimate: bool,
        chained: bool,
        wave: usize,
    },
}

impl Scheme {
    /// `old`, `fifo`, `s<stretch>`; a `w<units>` suffix submits the units in waves, and a
    /// `-async` suffix chains the passes from async code (`s4w14-async`).
    fn parse(name: &str) -> Result<Self, String> {
        let (base, chained) = match name.strip_suffix("-async") {
            Some(base) => (base, false),
            None => (name, true),
        };
        let (base, wave) = match base.split_once('w') {
            Some((base, wave)) => (base, keel_bench::count(wave)?),
            None => (base, 0),
        };
        let (base, estimate) = match base.strip_suffix('e') {
            Some(base) => (base, true),
            None => (base, false),
        };
        Ok(match base {
            "old" if name == "old" => Self::Old,
            "fifo" if !estimate => Self::Fifo { chained, wave },
            _ => Self::Service {
                estimate,
                stretch: base
                    .strip_prefix('s')
                    .and_then(|stretch| stretch.parse::<f32>().ok())
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .ok_or_else(|| format!("unknown scheme {name}"))?,
                chained,
                wave,
            },
        })
    }

    fn name(self) -> String {
        let suffix = |chained, wave| {
            let wave = if wave > 0 {
                format!("w{wave}")
            } else {
                String::new()
            };
            format!("{wave}{}", if chained { "" } else { "-async" })
        };
        match self {
            Self::Old => "old".into(),
            Self::Fifo { chained, wave } => format!("fifo{}", suffix(chained, wave)),
            Self::Service {
                stretch,
                estimate,
                chained,
                wave,
            } => format!(
                "s{stretch}{}{}",
                if estimate { "e" } else { "" },
                suffix(chained, wave)
            ),
        }
    }

    fn pool(self, threads: usize) -> Pool {
        let mut lane = LaneConfig {
            weight: 4,
            group_parallel: Some((threads / 2).max(1)),
            aging: Duration::from_millis(50),
            long_task: Duration::from_millis(10),
            ..LaneConfig::new("request")
        };
        if let Self::Service { stretch, .. } = self {
            lane.order = GroupOrder::Service { stretch };
            lane.aging = Duration::MAX;
        }
        Pool::new(PoolConfig {
            threads,
            lanes: vec![lane],
            ..PoolConfig::default()
        })
        .unwrap()
    }
}

struct Context {
    model: DeepseekV41,
    /// Cache shared by small requests, warmed with their histories.
    warm: MapStore,
    inflight: Inflight,
    mid: Arc<[u8]>,
    large: Arc<[u8]>,
    /// Worker time to encode one KiB, in nanoseconds; set by calibration.
    per_kib: AtomicU64,
}

impl Context {
    fn per_kib(&self) -> Duration {
        Duration::from_nanos(self.per_kib.load(Ordering::Relaxed))
    }
}

/// One request's body and the cache it tokenizes against.
struct Request {
    body: Arc<[u8]>,
    /// Large requests run cold: a fresh store of their own.
    cold: Option<MapStore>,
}

impl Request {
    fn new(context: &Context, class: Class, nonce: u64) -> Self {
        match class {
            Class::Small => Self {
                body: small_body(nonce % SESSIONS, Some(nonce)).into(),
                cold: None,
            },
            Class::Mid => Self {
                body: context.mid.clone(),
                cold: Some(MapStore::default()),
            },
            Class::Large => Self {
                body: context.large.clone(),
                cold: Some(MapStore::default()),
            },
        }
    }

    fn parts<'a>(&'a self, context: &'a Context) -> Parts<'a> {
        let component = context.model.tokenization();
        Parts {
            tokenizer: component.tokenizer(),
            policy: component.policy(),
            store: Some(match &self.cold {
                Some(store) => store as &dyn ChunkStore,
                None => &context.warm,
            }),
            inflight: self.cold.is_none().then_some(&context.inflight),
            encode_per_kib: None,
        }
    }
}

const SESSIONS: u64 = 64;

/// A ~4 KiB conversation: a shared system prompt, a session-specific history and a final
/// user turn that is new for every request.
fn small_body(session: u64, nonce: Option<u64>) -> Vec<u8> {
    let system: String = (0..24)
        .map(|i| format!("Rule {i}: answer briefly and cite the source.\n"))
        .collect();
    let mut messages = vec![serde_json::json!({"role": "system", "content": system})];
    for turn in 0..4 {
        let text: String = (0..14)
            .map(|line| format!("Session {session} turn {turn} line {line}: some context. "))
            .collect();
        messages.push(serde_json::json!({"role": "user", "content": text}));
        messages
            .push(serde_json::json!({"role": "assistant", "content": format!("Noted {turn}.")}));
    }
    let last = match nonce {
        Some(nonce) => format!("Request {nonce}: what follows from the above?"),
        None => "Warm-up: summarize.".into(),
    };
    messages.push(serde_json::json!({"role": "user", "content": last}));
    serde_json::to_vec(&serde_json::json!({"model": "m", "messages": messages})).unwrap()
}

/// A body of four long messages, `lines` lines each.
fn long_body(lines: usize) -> Vec<u8> {
    let messages: Vec<_> = (0..4)
        .map(|message| {
            let content: String = (0..lines)
                .map(|i| format!("Line {}: public text. Hello ✓\n", message * lines + i))
                .collect();
            let role = if message % 2 == 0 {
                "user"
            } else {
                "assistant"
            };
            serde_json::json!({"role": role, "content": content})
        })
        .collect();
    serde_json::to_vec(&serde_json::json!({"model": "m", "messages": messages})).unwrap()
}

/// Conversion, media pass and rendering.
fn front(model: &DeepseekV41, body: &[u8]) -> Rendered {
    let mut request = convert(Surface::Chat, body, &[])
        .map_err(|_| "protocol")
        .unwrap()
        .request;
    let media = media_pass(
        &mut request,
        &Fetched::default(),
        model.planner().unwrap(),
        &Limits::default(),
    )
    .map_err(|_| "media")
    .unwrap();
    assert!(media.is_empty());
    model
        .prepare(&request, &media)
        .map_err(|_| "prepare")
        .unwrap()
        .prompt
}

const NO_MEDIA: &[MediaItem] = &[];

/// The whole request as one task.
async fn one_task(context: Arc<Context>, group: Group, request: Request) -> usize {
    group
        .spawn(move || {
            let group = Group::current().unwrap();
            let rendered = front(&context.model, &request.body);
            let expander = context.model.tokenization().media_expander(NO_MEDIA);
            let parts = request.parts(&context);
            tokenize(&rendered, &parts, expander.as_ref(), &group)
                .map_err(|_| "tokenize")
                .unwrap()
                .ids
                .len()
        })
        .await
        .unwrap()
}

/// What the tokenization plan pass leaves to do.
enum Planned {
    Done(usize),
    /// The batch covers the units before `next`.
    Units {
        planned: Arc<Plan>,
        rendered: Arc<Rendered>,
        batch: Batch<Encoded>,
        next: usize,
    },
}

fn units_batch(
    group: &Group,
    context: Arc<Context>,
    planned: Arc<Plan>,
    rendered: Arc<Rendered>,
    units: std::ops::Range<usize>,
    work: Option<Duration>,
) -> Batch<Encoded> {
    let encode = move |unit| {
        let group = Group::current().unwrap();
        let tokenizer = context.model.tokenization().tokenizer();
        encode_unit(&planned, unit, tokenizer, &rendered, &group)
            .map_err(|_| "encode")
            .unwrap()
    };
    match work {
        Some(work) => group.spawn_batch_estimated(units, work, encode),
        None => group.spawn_batch(units, encode),
    }
}

/// Plans on a worker. Work that did not qualify for units was encoded while planning and is
/// assembled right away; otherwise the units are submitted as one batch, with an estimate
/// if `estimate`, or the first `wave` of them.
fn plan_pass(
    context: Arc<Context>,
    request: Arc<Request>,
    rendered: Arc<Rendered>,
    wave: usize,
    estimate: bool,
) -> Planned {
    let group = Group::current().unwrap();
    let planned = plan(&rendered, &request.parts(&context), &group)
        .map_err(|_| "plan")
        .unwrap();
    if planned.units() == 0 {
        return Planned::Done(assemble_pass(
            &context,
            &request,
            &rendered,
            &planned,
            Vec::new(),
        ));
    }
    let planned = Arc::new(planned);
    let next = if wave == 0 {
        planned.units()
    } else {
        wave.min(planned.units())
    };
    let work = (estimate && next == planned.units()).then(|| planned.estimate(context.per_kib()));
    let batch = units_batch(
        &group,
        context,
        planned.clone(),
        rendered.clone(),
        0..next,
        work,
    );
    Planned::Units {
        planned,
        rendered,
        batch,
        next,
    }
}

fn assemble_pass(
    context: &Context,
    request: &Request,
    rendered: &Rendered,
    planned: &Plan,
    encoded: Vec<Encoded>,
) -> usize {
    let group = Group::current().unwrap();
    let expander = context.model.tokenization().media_expander(NO_MEDIA);
    assemble(
        planned,
        encoded,
        rendered,
        &request.parts(context),
        expander.as_ref(),
        &group,
    )
    .map_err(|_| "assemble")
    .unwrap()
    .ids
    .len()
}

/// Every pass a task of its own. With `chained`, a pass submits its successor from the
/// worker before returning, so the async side is off the critical path; otherwise the async
/// side submits each pass after awaiting the previous one. A nonzero `wave` submits the units
/// in batches of that size, each after the previous completed, so each wave is keyed with
/// the service the request has used so far.
async fn passes(
    context: Arc<Context>,
    group: Group,
    request: Request,
    chained: bool,
    wave: usize,
    estimate: bool,
) -> usize {
    let request = Arc::new(request);
    let (shared, own) = (context.clone(), request.clone());
    let planned = if chained {
        group
            .spawn(move || {
                let rendered = Arc::new(front(&shared.model, &own.body));
                Group::current()
                    .unwrap()
                    .spawn(move || plan_pass(shared, own, rendered, wave, estimate))
            })
            .await
            .unwrap()
            .await
            .unwrap()
    } else {
        let rendered = Arc::new(
            group
                .spawn(move || front(&shared.model, &own.body))
                .await
                .unwrap(),
        );
        let (shared, own) = (context.clone(), request.clone());
        group
            .spawn(move || plan_pass(shared, own, rendered, wave, estimate))
            .await
            .unwrap()
    };
    let (planned, rendered, mut batch, mut next) = match planned {
        Planned::Done(tokens) => return tokens,
        Planned::Units {
            planned,
            rendered,
            batch,
            next,
        } => (planned, rendered, batch, next),
    };
    let mut encoded = Vec::with_capacity(planned.units());
    loop {
        encoded.extend(batch.await.unwrap());
        if next == planned.units() {
            break;
        }
        let end = (next + wave).min(planned.units());
        batch = units_batch(
            &group,
            context.clone(),
            planned.clone(),
            rendered.clone(),
            next..end,
            None,
        );
        next = end;
    }
    group
        .spawn(move || assemble_pass(&context, &request, &rendered, &planned, encoded))
        .await
        .unwrap()
}

async fn run(scheme: Scheme, context: Arc<Context>, group: Group, request: Request) -> usize {
    match scheme {
        Scheme::Old => one_task(context, group, request).await,
        Scheme::Fifo { chained, wave } => {
            passes(context, group, request, chained, wave, false).await
        }
        Scheme::Service {
            chained,
            wave,
            estimate,
            ..
        } => passes(context, group, request, chained, wave, estimate).await,
    }
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .build()
        .unwrap()
}

/// Compare request-lane scheduling with a model checkpoint.
#[derive(clap::Parser)]
struct Args {
    #[arg(value_enum, env = "MIX_MODE", default_value = "mixed")]
    mode: Mode,
    #[arg(long, env = "KEEL_DEEPSEEK_V41_MODEL")]
    checkpoint: PathBuf,
    #[arg(long, env="MIX_THREADS", default_value_t=14, value_parser=keel_bench::count)]
    threads: usize,
    /// Calibration and single-request iterations.
    #[arg(long, env="MIX_SOLO", default_value_t=20, value_parser=keel_bench::count)]
    samples: usize,
    /// Override the calibrated encoding cost per KiB.
    #[arg(long, env="MIX_PER_KIB_US", value_parser=keel_bench::positive)]
    per_kib_us: Option<f64>,
    #[arg(long, env="MIX_LOAD", default_value_t=0.7, value_parser=keel_bench::positive)]
    load: f64,
    /// Duration of each Poisson arrival segment.
    #[arg(long, env="MIX_SECONDS", default_value_t=6.0, value_parser=keel_bench::positive)]
    seconds: f64,
    #[arg(long, env="MIX_CYCLES", default_value_t=15, value_parser=keel_bench::count)]
    cycles: usize,
    /// Relative arrival weights for small, 1 MB and 3.4 MB requests.
    #[arg(long, env="MIX_COUNTS", default_value="300:3:1", value_parser=weights)]
    counts: [f64; 3],
    #[arg(long, env="MIX_SCHEMES", default_value="old,fifo,s1,s4,s16", value_delimiter=',', value_parser=Scheme::parse)]
    schemes: Vec<Scheme>,
    #[arg(long, env = "MIX_SEED", default_value_t = 1)]
    seed: u64,
    /// Append kept requests (cycle, scheme, class, offset ms, latency ms).
    #[arg(long, env = "MIX_DUMP")]
    dump: Option<PathBuf>,
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum Mode {
    Calibrate,
    Solo,
    Mixed,
}

fn weights(value: &str) -> Result<[f64; 3], &'static str> {
    let error = "expected three nonnegative weights with a positive total, e.g. 300:3:1";
    let mut parts = value.split(':');
    let mut counts = [0.; 3];
    for count in &mut counts {
        *count = parts
            .next()
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|&v| v >= 0.)
            .ok_or(error)?;
    }
    let sum = counts.iter().sum::<f64>();
    if parts.next().is_some() || sum == 0. || !sum.is_finite() {
        return Err(error);
    }
    Ok(counts)
}

fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1e3
}

fn calibrate(context: &Arc<Context>, args: &Args) -> [f64; 3] {
    let iterations = args.samples;
    let threads = args.threads;
    let pool = Scheme::Fifo {
        chained: true,
        wave: 0,
    }
    .pool(threads);
    let runtime = runtime();
    let lane = pool.lane("request").unwrap();
    let mut cpu = [0.0; 3];
    for (index, class) in Class::ALL.into_iter().enumerate() {
        let mut walls = Vec::new();
        let before = pool.stats().lanes[0].run_time;
        for nonce in 0..iterations as u64 {
            let request = Request::new(context, class, nonce + 1_000_000);
            let group = pool.group(&lane);
            let start = Instant::now();
            runtime.block_on(passes(context.clone(), group, request, true, 0, false));
            walls.push(start.elapsed());
        }
        thread::sleep(Duration::from_millis(5));
        let used = pool.stats().lanes[0].run_time - before;
        cpu[index] = millis(used) / iterations as f64;
        walls.sort_unstable();
        println!(
            "calibrate class={} cpu_ms={:.3} wall_p50_ms={:.3}",
            class.name(),
            cpu[index],
            millis(keel_bench::quantile(&walls, 500))
        );
    }
    let per_kib = match args.per_kib_us {
        Some(us) => Duration::from_secs_f64(us / 1e6),
        None => encode_cost(context, &pool, iterations),
    };
    context
        .per_kib
        .store(per_kib.as_nanos() as u64, Ordering::Relaxed);
    println!(
        "calibrate encode_per_kib_us={:.1}",
        per_kib.as_secs_f64() * 1e6
    );
    cpu
}

/// Worker time per KiB of text in the encoding units of the large bodies, run alone.
fn encode_cost(context: &Context, pool: &Pool, iterations: usize) -> Duration {
    let lane = pool.lane("request").unwrap();
    let tokenizer = context.model.tokenization().tokenizer();
    let (mut used, mut bytes) = (Duration::ZERO, 0usize);
    for class in [Class::Mid, Class::Large] {
        for nonce in 0..iterations.div_ceil(4).max(1) as u64 {
            let request = Request::new(context, class, nonce + 3_000_000);
            let group = pool.group(&lane);
            let rendered = front(&context.model, &request.body);
            let planned = plan(&rendered, &request.parts(context), &group)
                .map_err(|_| "plan")
                .unwrap();
            let before = pool.stats().lanes[0].run_time;
            group
                .scope(|scope| {
                    scope
                        .spawn_batch(0..planned.units(), |unit| {
                            encode_unit(&planned, unit, tokenizer, &rendered, &group)
                                .map_err(|_| "encode")
                                .unwrap();
                        })
                        .join()
                })
                .unwrap();
            thread::sleep(Duration::from_millis(5));
            used += pool.stats().lanes[0].run_time - before;
            bytes += planned.unit_bytes();
        }
    }
    used.mul_f64(1024.0 / bytes.max(1) as f64)
}

fn solo(context: &Arc<Context>, threads: usize, iterations: usize) {
    let runtime = runtime();
    let pool = Scheme::Old.pool(threads);
    let lane = pool.lane("request").unwrap();
    // A pass hop through async code: an empty task awaited, then the next submitted.
    let mut hops: Vec<Duration> = (0..2_000)
        .map(|_| {
            let group = pool.group(&lane);
            runtime.block_on(async {
                let start = Instant::now();
                group.spawn(|| ()).await.unwrap();
                group.spawn(|| ()).await.unwrap();
                start.elapsed()
            })
        })
        .collect();
    hops.sort_unstable();
    // A hop chained on the worker: a task submits its successor and returns it.
    let mut chained: Vec<Duration> = (0..2_000)
        .map(|_| {
            let group = pool.group(&lane);
            runtime.block_on(async {
                let start = Instant::now();
                group
                    .spawn(|| Group::current().unwrap().spawn(|| ()))
                    .await
                    .unwrap()
                    .await
                    .unwrap();
                start.elapsed()
            })
        })
        .collect();
    chained.sort_unstable();
    let single: Vec<Duration> = (0..2_000)
        .map(|_| {
            let group = pool.group(&lane);
            runtime.block_on(async {
                let start = Instant::now();
                group.spawn(|| ()).await.unwrap();
                start.elapsed()
            })
        })
        .collect();
    let mut single = single;
    single.sort_unstable();
    println!(
        "solo empty task p50_us={:.1}; two passes via async p50_us={:.1}; two passes chained p50_us={:.1}",
        millis(keel_bench::quantile(&single, 500)) * 1e3,
        millis(keel_bench::quantile(&hops, 500)) * 1e3,
        millis(keel_bench::quantile(&chained, 500)) * 1e3,
    );
    // Blocks of consecutive requests per scheme, rotating the schemes over rounds, so drift
    // affects them alike and workers are as warm as under steady traffic.
    let schemes = [
        Scheme::Old,
        Scheme::Fifo {
            chained: false,
            wave: 0,
        },
        Scheme::Fifo {
            chained: true,
            wave: 0,
        },
    ];
    let pools: Vec<Pool> = schemes.iter().map(|scheme| scheme.pool(threads)).collect();
    for class in Class::ALL {
        let block = if class == Class::Small {
            iterations * 10
        } else {
            iterations.div_ceil(5).max(1)
        };
        let mut walls = vec![Vec::new(); schemes.len()];
        let mut nonce = 2_000_000;
        for round in 0..5 {
            for offset in 0..schemes.len() {
                let index = (round + offset) % schemes.len();
                let pool = &pools[index];
                for _ in 0..block {
                    nonce += 1;
                    let request = Request::new(context, class, nonce);
                    let group = pool.group(&pool.lane("request").unwrap());
                    let start = Instant::now();
                    runtime.block_on(run(schemes[index], context.clone(), group, request));
                    walls[index].push(start.elapsed());
                }
            }
        }
        for (index, walls) in walls.iter_mut().enumerate() {
            walls.sort_unstable();
            println!(
                "solo scheme={} class={} n={} p50_ms={:.4} p10_ms={:.4} p90_ms={:.4}",
                ["one-task", "passes-async", "passes-chained"][index],
                class.name(),
                walls.len(),
                millis(keel_bench::quantile(walls, 500)),
                millis(keel_bench::quantile(walls, 100)),
                millis(keel_bench::quantile(walls, 900)),
            );
        }
    }
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn arrivals(
    random: &mut Random,
    rate: f64,
    counts: &[f64],
    seconds: f64,
) -> Vec<(Duration, Class)> {
    let total: f64 = counts.iter().sum();
    let mut arrivals = Vec::new();
    let mut at = -(1.0 - random.next()).ln() / rate;
    while at < seconds {
        let mut pick = random.next() * total;
        let class = Class::ALL
            .into_iter()
            .zip(counts)
            .find(|(_, count)| {
                pick -= **count;
                pick < 0.0
            })
            .map_or(Class::Large, |(class, _)| class);
        arrivals.push((Duration::from_secs_f64(at), class));
        at += -(1.0 - random.next()).ln() / rate;
    }
    arrivals
}

/// One request's outcome: class, arrival offset and latency.
type Record = (Class, Duration, Duration);

/// Runs one segment: the arrivals against one scheme's pool; returns the records and the
/// time from the first scheduled arrival to the last completion.
fn segment(
    context: &Arc<Context>,
    scheme: Scheme,
    pool: &Pool,
    runtime: &tokio::runtime::Runtime,
    arrivals: &[(Duration, Class)],
    nonce: &mut u64,
) -> (Vec<Record>, Duration) {
    let lane = pool.lane("request").unwrap();
    let done = Arc::new(Mutex::new(Vec::with_capacity(arrivals.len())));
    let start = Instant::now() + Duration::from_millis(20);
    let mut handles = Vec::with_capacity(arrivals.len());
    for &(offset, class) in arrivals {
        *nonce += 1;
        let request = Request::new(context, class, *nonce);
        let arrival = start + offset;
        thread::sleep(arrival.saturating_duration_since(Instant::now()));
        let group = pool.group(&lane);
        let (context, done) = (context.clone(), done.clone());
        handles.push(runtime.spawn(async move {
            run(scheme, context, group, request).await;
            let finished = Instant::now();
            done.lock()
                .unwrap()
                .push((class, offset, finished - arrival, finished));
        }));
    }
    runtime.block_on(async {
        for handle in handles {
            handle.await.unwrap();
        }
    });
    let done = Arc::into_inner(done).unwrap().into_inner().unwrap();
    let end = done.iter().map(|record| record.3).max().unwrap_or(start);
    let records = done
        .into_iter()
        .map(|(class, offset, latency, _)| (class, offset, latency))
        .collect();
    (records, end.saturating_duration_since(start))
}

/// Interleaves the schemes: every cycle draws new Poisson arrivals and runs them against each
/// scheme in turn (rotating the order), so drifting background load affects all schemes
/// alike. A cycle in which any segment ends more than 1.5 s after its window (longer than a
/// large request takes at the target load) ran beyond capacity, because background load
/// changed after calibration, and is left out for every scheme.
fn mixed(context: &Arc<Context>, args: &Args, cpu: [f64; 3]) {
    let Args {
        load,
        seconds,
        cycles,
        threads,
        counts,
        ..
    } = *args;
    let total: f64 = counts.iter().sum();
    let demand: f64 = counts.iter().zip(cpu).map(|(c, ms)| c * ms).sum::<f64>() / total;
    let rate = load * threads as f64 / (demand / 1e3);
    let shares: Vec<String> = counts
        .iter()
        .zip(cpu)
        .map(|(count, ms)| format!("{:.2}", count * ms / total / demand))
        .collect();
    println!(
        "mixed load={load} rate_per_s={rate:.1} segment_s={seconds} cycles={cycles} work_shares={} threads={threads}",
        shares.join(":")
    );
    let schemes = &args.schemes;
    let pools: Vec<Pool> = schemes.iter().map(|scheme| scheme.pool(threads)).collect();
    let runtime = runtime();
    let mut random = Random(args.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let warmup = Duration::from_secs_f64(seconds * 0.1);
    let mut kept: Vec<Vec<Record>> = vec![Vec::new(); schemes.len()];
    let mut served = vec![(0usize, Duration::ZERO); schemes.len()];
    let mut nonce = 10_000_000;
    let mut dropped = 0;
    for cycle in 0..cycles {
        let arrivals = arrivals(&mut random, rate, &counts, seconds);
        let mut results = vec![None; schemes.len()];
        for offset in 0..schemes.len() {
            let index = (cycle + offset) % schemes.len();
            let outcome = segment(
                context,
                schemes[index],
                &pools[index],
                &runtime,
                &arrivals,
                &mut nonce,
            );
            results[index] = Some(outcome);
        }
        let spans: Vec<f64> = results
            .iter()
            .map(|result| result.as_ref().unwrap().1.as_secs_f64())
            .collect();
        let overloaded = spans.iter().any(|&span| span > seconds + 1.5);
        eprintln!(
            "cycle {cycle} requests={} spans_s={:?} load={}{}",
            arrivals.len(),
            spans
                .iter()
                .map(|span| (span * 100.0).round() / 100.0)
                .collect::<Vec<_>>(),
            std::fs::read_to_string("/proc/loadavg")
                .map(|load| load.split(' ').next().unwrap_or("").to_owned())
                .unwrap_or_default(),
            if overloaded { " dropped" } else { "" }
        );
        if overloaded {
            dropped += 1;
            continue;
        }
        for (index, result) in results.into_iter().enumerate() {
            let (records, span) = result.unwrap();
            served[index].0 += records.len();
            served[index].1 += span;
            if let Some(path) = &args.dump {
                use std::io::Write;
                let mut file = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                    .unwrap();
                for (class, offset, latency) in &records {
                    writeln!(
                        file,
                        "{cycle} {} {} {:.3} {:.4}",
                        schemes[index].name(),
                        class.name(),
                        millis(*offset),
                        millis(*latency)
                    )
                    .unwrap();
                }
            }
            kept[index].extend(records.into_iter().filter(|record| record.1 >= warmup));
        }
    }
    println!("mixed kept_cycles={} dropped={dropped}", cycles - dropped);
    let groups: [(&str, &[Class]); 4] = [
        ("small", &[Class::Small]),
        ("1MB", &[Class::Mid]),
        ("3.4MB", &[Class::Large]),
        ("large", &[Class::Mid, Class::Large]),
    ];
    for (name, classes) in groups {
        for (index, scheme) in schemes.iter().enumerate() {
            let mut latencies: Vec<Duration> = kept[index]
                .iter()
                .filter(|record| classes.contains(&record.0))
                .map(|record| record.2)
                .collect();
            if latencies.is_empty() {
                continue;
            }
            latencies.sort_unstable();
            let stats = keel_bench::Latency::from_sorted("ms", &latencies, millis);
            println!("mixed scheme={} class={name} {stats}", scheme.name());
        }
    }
    for (index, scheme) in schemes.iter().enumerate() {
        let (count, span) = served[index];
        println!(
            "mixed scheme={} throughput_rps={:.1} requests={count} busy_s={:.2} long_tasks={}",
            scheme.name(),
            count as f64 / span.as_secs_f64().max(f64::MIN_POSITIVE),
            span.as_secs_f64(),
            pools[index].stats().lanes[0].long_tasks
        );
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Args = keel_bench::parse(env!("CARGO_CRATE_NAME"));
    let model = DeepseekV41::load(&args.checkpoint, Policy::default())?;
    let threads = args.threads;
    let context = Arc::new(Context {
        model,
        warm: MapStore::default(),
        inflight: Inflight::default(),
        mid: long_body(7_000).into(),
        large: long_body(24_000).into(),
        per_kib: AtomicU64::new(0),
    });
    eprintln!(
        "bodies small={} 1MB={} 3.4MB={}",
        small_body(0, Some(0)).len(),
        context.mid.len(),
        context.large.len()
    );
    {
        // Warm every session's history into the shared cache.
        let pool = Scheme::Fifo {
            chained: true,
            wave: 0,
        }
        .pool(threads);
        let group = pool.group(&pool.lane("request").unwrap());
        for session in 0..SESSIONS {
            let rendered = front(&context.model, &small_body(session, None));
            let request = Request::new(&context, Class::Small, session);
            let expander = context.model.tokenization().media_expander(NO_MEDIA);
            tokenize(
                &rendered,
                &request.parts(&context),
                expander.as_ref(),
                &group,
            )
            .map_err(|_| "warm")
            .unwrap();
        }
    }
    match args.mode {
        Mode::Calibrate => {
            calibrate(&context, &args);
        }
        Mode::Solo => solo(&context, threads, args.samples),
        Mode::Mixed => {
            let cpu = calibrate(&context, &args);
            mixed(&context, &args, cpu);
        }
    }
    Ok(())
}
