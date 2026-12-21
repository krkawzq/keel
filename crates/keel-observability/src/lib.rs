//! Process-scoped, bounded observation queues and request diagnostics.
//! Raw messages, prompts, plugin errors and credentials must stay out of events.
use serde::{Deserialize, Serialize};
use std::time::Duration;
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Record {
    pub timestamp_us: u64,
    pub instance: String,
    pub source: String,
    pub sequence: u64,
    pub component: String,
    pub event: String,
    pub level: String,
    pub request_id: String,
    pub req_id: String,
    pub fields: serde_json::Map<String, serde_json::Value>,
}
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum View {
    #[default]
    Logs,
    Requests,
    Incidents,
    Detail,
}
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Query {
    #[serde(skip)]
    pub view: View,
    pub filters: BTreeMap<String, String>,
    pub cursor: Option<(u64, u64, String)>,
    pub active: bool,
    pub node: String,
    pub stalled_for_us: u64,
    pub limit: usize,
    pub before_us: u64,
    pub since_us: u64,
    pub model: String,
    pub tier: String,
    pub stage: String,
    pub component: String,
    pub event: String,
    pub outcome: String,
    pub request_id: String,
    pub level: String,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Page {
    pub records: Vec<Record>,
    pub truncated: bool,
    pub source: String,
}
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct Tuning {
    pub level: Option<String>,
    pub sample_ratio: Option<f64>,
    pub component: Option<String>,
    pub request_id: Option<String>,
    pub duration_secs: Option<u64>,
}

pub fn filter_key(key: &str) -> bool {
    matches!(
        key,
        "error_code"
            | "parser_code"
            | "surface"
            | "replica"
            | "prefill_node"
            | "decode_node"
            | "http_status"
            | "retry"
            | "frontier_hit"
            | "runtime_revision"
            | "min_ttft_us"
            | "min_output_gap_us"
            | "min_output_tail_us"
            | "min_prompt_tokens"
    )
}
pub fn filter_field(key: &str) -> &str {
    if key == "min_output_gap_us" {
        "max_output_gap_us"
    } else {
        key.strip_prefix("min_").unwrap_or(key)
    }
}
mod archive;
mod diagnostics;
pub use diagnostics::{REPORTS, report};
mod metrics;
mod output;
pub mod sources;
mod store;
use arc_swap::ArcSwapOption;
pub use metrics::{count, gauge, observe};
use parking_lot::Mutex;
use serde_json::{Value, json};
use smallvec::SmallVec;
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    path::PathBuf,
    sync::{
        Arc, LazyLock, OnceLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed},
        mpsc::{self, SyncSender},
    },
    thread,
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use store::is_terminal;
pub use store::{incident, terminal};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub enabled: bool,
    pub level: String,
    pub modules: BTreeMap<String, String>,
    pub sample_ratio: f64,
    pub stderr: bool,
    pub format: String,
    pub directory: Option<PathBuf>,
    pub file_size_mb: u64,
    pub max_files: usize,
    pub queue_capacity: usize,
    pub history_capacity: usize,
    pub memory_mb: usize,
    pub slow_ttft_ms: u64,
    pub slow_output_gap_ms: u64,
    pub stalled_request_ms: u64,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            enabled: true,
            level: "info".into(),
            modules: BTreeMap::new(),
            sample_ratio: 0.01,
            stderr: true,
            format: "json".into(),
            directory: None,
            file_size_mb: 256,
            max_files: 8,
            queue_capacity: 8192,
            history_capacity: 16384,
            memory_mb: 64,
            slow_ttft_ms: 5000,
            slow_output_gap_ms: 1000,
            stalled_request_ms: 30000,
        }
    }
}
fn severity(level: &str) -> Option<u8> {
    ["trace", "debug", "info", "warn", "error"]
        .iter()
        .position(|s| *s == level)
        .map(|v| v as u8)
}
impl Config {
    pub fn validate(&self) -> Result<(), String> {
        if severity(&self.level).is_none()
            || self.modules.values().any(|l| severity(l).is_none())
            || !(0.0..=1.0).contains(&self.sample_ratio)
            || !matches!(self.format.as_str(), "json" | "text")
            || !(64..=262144).contains(&self.queue_capacity)
            || !(1..=1_000_000).contains(&self.history_capacity)
            || !(1..=4096).contains(&self.memory_mb)
            || !(1..=1024).contains(&self.max_files)
            || !(1..=65536).contains(&self.file_size_mb)
        {
            return Err("invalid observability configuration".into());
        }
        Ok(())
    }
}

pub fn now_us() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64
}
/// Process entropy separates restarts. The counter keeps generation off the I/O path.
pub fn new_id() -> u128 {
    static SEED: OnceLock<u128> = OnceLock::new();
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let seed = *SEED.get_or_init(|| {
        use std::hash::{BuildHasher, RandomState};
        let h = RandomState::new();
        ((h.hash_one(0u64) as u128) << 64) | h.hash_one(1u64) as u128
    });
    let seq = NEXT.fetch_add(1, Relaxed);
    seed ^ (mix(seq) as u128) << 64 ^ seq as u128
}
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
static CURRENT: LazyLock<ArcSwapOption<Hub>> = LazyLock::new(ArcSwapOption::empty);
static RUNNING: AtomicBool = AtomicBool::new(false);
static OVERRIDE_UNTIL: AtomicU64 = AtomicU64::new(0);
static INDEXED: AtomicBool = AtomicBool::new(false);
// A tag collision only enables extra diagnostics. The tag never resolves identity.
static COMPACT: [AtomicU64; 16384] = [const { AtomicU64::new(0) }; 16384];

/// Queryable services maintain live progress. A console has no consumer for
/// high frequency counters and only builds detailed traces for selected jobs.
#[inline]
pub fn indexed() -> bool {
    INDEXED.load(Relaxed)
}
#[inline]
pub fn progress(req: u64) -> bool {
    indexed() || detail_for(req)
}

/// Avoid building optional high-volume records until a job is selected.
/// A live override must also affect jobs which are already executing.
#[inline]
pub fn detail_for(req: u64) -> bool {
    enabled()
        && (req == 0 || COMPACT[req as usize % COMPACT.len()].load(Relaxed) != req || {
            let expires = OVERRIDE_UNTIL.load(Relaxed);
            expires != 0 && expires > now_us()
        })
}
#[inline]
pub fn trace_progress(id: u128) -> bool {
    indexed() || sampled(id)
}

#[inline]
pub fn enabled() -> bool {
    RUNNING.load(Relaxed)
}
pub type Export = Box<dyn Fn(&[Record]) + Send + 'static>;
struct Hub {
    cfg: Config,
    indexed: bool,
    verbose: bool,
    exporting: bool,
    source: String,
    instance: String,
    seq: AtomicU64,
    tx: SyncSender<Command>,
    pending: AtomicUsize,
    stopping: AtomicBool,
    store: Mutex<store::Store>,
    metrics: metrics::Registry,
    overrides: ArcSwapOption<(Tuning, u64)>,
    dropped: AtomicU64,
    received: AtomicU64,
    writer_errors: AtomicU64,
    output_bytes: AtomicUsize,
    output_dropped: AtomicU64,
    loss: output::Loss,
}
// The queue reserves its slots once. Inline storage avoids a box on every event.
#[allow(clippy::large_enum_variant)]
enum Command {
    Local(Event),
    Bind(u64, u128),
    Remote(Vec<Record>),
    Flush(SyncSender<()>),
}
impl Command {
    fn records(&self) -> usize {
        match self {
            Self::Remote(rows) => rows.len(),
            _ => 1,
        }
    }

    // One FIFO preserves binding order. Leave room for terminal summaries
    // even when remote observations or local warnings flood the recorder.
    fn ceiling(&self, capacity: usize) -> usize {
        match self {
            Self::Local(e) if e.audit || is_terminal(e.component, e.name) => capacity,
            Self::Flush(_) => capacity,
            Self::Remote(rows)
                if rows.iter().any(|r| {
                    terminal(r)
                        || r.level == "audit"
                        || r.fields.get("audit") == Some(&Value::Bool(true))
                }) =>
            {
                capacity
            }
            Self::Local(e) if e.level < 3 && !e.priority() => capacity * 3 / 4,
            _ => capacity * 7 / 8,
        }
    }
}

impl Hub {
    fn new(
        cfg: Config,
        source: &str,
        indexed: bool,
        exporting: bool,
    ) -> (Arc<Self>, mpsc::Receiver<Command>) {
        let (tx, rx) = mpsc::sync_channel(cfg.queue_capacity);
        let h = Arc::new(Hub {
            indexed,
            exporting,
            verbose: severity(&cfg.level).is_some_and(|v| v <= 1)
                || cfg
                    .modules
                    .values()
                    .any(|l| severity(l).is_some_and(|v| v <= 1)),
            cfg,
            source: source.to_owned(),
            instance: format!("{:032x}", new_id()),
            seq: AtomicU64::new(1),
            tx,
            pending: AtomicUsize::new(0),
            stopping: AtomicBool::new(false),
            store: Mutex::default(),
            metrics: metrics::Registry::default(),
            overrides: ArcSwapOption::empty(),
            received: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
            writer_errors: AtomicU64::new(0),
            output_bytes: AtomicUsize::new(0),
            output_dropped: AtomicU64::new(0),
            loss: Default::default(),
        });
        (h, rx)
    }

    fn send(&self, c: Command) -> bool {
        let n = c.records();
        let ceiling = c.ceiling(self.cfg.queue_capacity);
        if self
            .pending
            .fetch_update(Relaxed, Relaxed, |depth| {
                depth.checked_add(n).filter(|&next| next <= ceiling)
            })
            .is_err()
        {
            self.dropped.fetch_add(n as u64, Relaxed);
            return false;
        }
        if self.tx.try_send(c).is_err() {
            self.pending.fetch_sub(n, Relaxed);
            self.dropped.fetch_add(n as u64, Relaxed);
            false
        } else {
            true
        }
    }
    fn sample(&self, id: u128) -> bool {
        let over = self.overrides.load();
        let mut ratio = self.cfg.sample_ratio;
        if let Some(t) = over.as_ref().filter(|t| t.1 > now_us()) {
            if t.0
                .request_id
                .as_deref()
                .and_then(|s| u128::from_str_radix(s, 16).ok())
                == Some(id)
            {
                return true;
            }
            ratio = t.0.sample_ratio.unwrap_or(ratio);
        }
        ratio == 1.0
            || id != 0 && (mix(id as u64 ^ (id >> 64) as u64) as f64) < ratio * u64::MAX as f64
    }
    fn threshold(&self, component: &str) -> u8 {
        let over = self.overrides.load();
        let custom = over
            .as_ref()
            .filter(|t| t.1 > now_us() && t.0.component.as_deref().is_none_or(|c| c == component))
            .and_then(|t| t.0.level.as_ref());
        severity(
            custom
                .or_else(|| self.cfg.modules.get(component))
                .unwrap_or(&self.cfg.level),
        )
        .unwrap_or(2)
    }
}
pub fn sampled(id: u128) -> bool {
    enabled() && CURRENT.load().as_ref().is_some_and(|h| h.sample(id))
}
pub fn bind(req: u64, trace: u128) {
    if enabled()
        && let Some(h) = CURRENT.load().as_ref()
    {
        let tag = if h.sample(trace) || trace == 0 || h.verbose {
            0
        } else {
            req
        };
        COMPACT[req as usize % COMPACT.len()].store(tag, Relaxed);
        h.send(Command::Bind(req, trace));
    }
}
pub fn ingest(records: Vec<Record>) {
    try_ingest(records);
}
pub fn try_ingest(records: Vec<Record>) -> bool {
    records.is_empty()
        || CURRENT
            .load()
            .as_ref()
            .is_some_and(|h| h.send(Command::Remote(records)))
}
pub fn overrides() -> Option<(Tuning, u64)> {
    CURRENT
        .load()
        .as_ref()?
        .overrides
        .load_full()
        .filter(|t| t.1 > now_us())
        .map(|t| (*t).clone())
}
/// Receipts carry the master sampling policy independently of local sink settings.
/// Repeated receipts leave the current configuration in place.
pub fn distribution() -> Option<(Tuning, u64)> {
    let h = CURRENT.load_full()?;
    let (mut tuning, until) = overrides().unwrap_or_else(|| (Tuning::default(), u64::MAX));
    tuning.sample_ratio.get_or_insert(h.cfg.sample_ratio);
    Some((tuning, until))
}
pub fn apply_remote(value: Option<(Tuning, u64)>) {
    if let Some(h) = CURRENT.load().as_ref()
        && value.as_ref() != h.overrides.load().as_deref()
    {
        let verbose_until = value
            .as_ref()
            .filter(|(t, _)| {
                t.request_id.is_some()
                    || t.level
                        .as_ref()
                        .and_then(|l| severity(l))
                        .is_some_and(|n| n <= 1)
                    || t.sample_ratio == Some(1.)
            })
            .map_or(0, |t| t.1);
        OVERRIDE_UNTIL.store(verbose_until, Relaxed);
        h.overrides.store(value.map(Arc::new));
    }
}
pub fn tune(t: Tuning) -> Result<(), String> {
    if !enabled() {
        return Err("observability disabled".into());
    }
    let secs = t.duration_secs.unwrap_or(300);
    if !(1..=86400).contains(&secs)
        || t.sample_ratio.is_some_and(|r| !(0.0..=1.0).contains(&r))
        || t.level.as_ref().is_some_and(|l| severity(l).is_none())
        || t.component
            .as_ref()
            .is_some_and(|s| s.is_empty() || s.len() > 64 || t.level.is_none())
        || t.request_id
            .as_ref()
            .is_some_and(|s| s.len() != 32 || !s.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        return Err("invalid observability override".into());
    }
    let clear = t.level.is_none() && t.request_id.is_none() && t.sample_ratio.is_none();
    apply_remote((!clear).then(|| (t, now_us() + secs * 1_000_000)));
    Ok(())
}
/// Return the same live projection as the active list, including when the start event aged out.
pub fn active_snapshot(id: &str) -> Option<Arc<Record>> {
    CURRENT.load_full()?.store.lock().active.get(id).cloned()
}
pub fn query(q: Query) -> Result<Page, String> {
    let h = CURRENT.load_full().ok_or("observability disabled")?;
    if q.view == View::Requests && !q.active {
        let rows = h.store.lock().archive.snapshot(&q);
        return Ok(archive::Archive::query(rows, q));
    }
    let rows = h.store.lock().snapshot(&q);
    Ok(store::page(rows, q))
}
pub fn status() -> Value {
    let Some(h) = CURRENT.load_full() else {
        return json!({"enabled":false});
    };
    let t = overrides();
    let s = h.store.lock();
    json!({
        "enabled": true,
        "level": t.as_ref().filter(|o|o.0.component.is_none()).and_then(|o|o.0.level.as_ref()).unwrap_or(&h.cfg.level),
        "sample_ratio": t.as_ref().and_then(|o|o.0.sample_ratio).unwrap_or(h.cfg.sample_ratio),
        "override": t,
        "received": h.received.load(Relaxed),
        "dropped": h.dropped.load(Relaxed),
        "writer_errors": h.writer_errors.load(Relaxed),
        "output_queue_bytes": h.output_bytes.load(Relaxed),
        "output_dropped": h.output_dropped.load(Relaxed),
        "active": s.active.len(),
        "retained": s.recent.len(),
        "evicted": s.evicted,
        "instance":h.instance,
        "retention":s.retention(),
        "stalled_request_ms":h.cfg.stalled_request_ms,
        "loss":h.loss.snapshot(),
        "queue_depth": h.pending.load(Relaxed)
    })
}
pub fn metrics() -> String {
    CURRENT
        .load_full()
        .map_or_else(String::new, |h| h.metrics.render(&h))
}

enum Field {
    Label(&'static str),
    Num(u64),
    Float(f64),
    Text(String),
    Flag(bool),
}
pub struct Event {
    component: &'static str,
    name: &'static str,
    req: Option<u64>,
    trace: u128,
    level: u8,
    detail: bool,
    audit: bool,
    ts: u64,
    fields: SmallVec<[(&'static str, Field); 4]>,
}
impl Event {
    #[inline]
    pub fn new(component: &'static str, event: &'static str) -> Self {
        Self {
            component,
            name: event,
            req: None,
            trace: 0,
            level: 2,
            detail: false,
            audit: false,
            ts: 0,
            fields: if component == "gateway" && event.starts_with("request.") && enabled() {
                SmallVec::with_capacity(if event == "request.started" { 10 } else { 38 })
            } else {
                SmallVec::new()
            },
        }
    }
    #[inline]
    pub fn trace(mut self, id: u128) -> Self {
        self.trace = id;
        self
    }
    #[inline]
    pub fn req(mut self, id: u64) -> Self {
        self.req = Some(id);
        self
    }
    #[inline]
    fn add(mut self, key: &'static str, value: Field) -> Self {
        if enabled() && self.fields.len() < 64 {
            self.fields.push((key, value))
        }
        self
    }
    #[inline]
    pub fn num(self, key: &'static str, value: u64) -> Self {
        self.add(key, Field::Num(value))
    }
    #[inline]
    pub fn float(self, key: &'static str, value: f64) -> Self {
        self.add(key, Field::Float(value))
    }
    #[inline]
    pub fn label(self, key: &'static str, value: &'static str) -> Self {
        self.add(key, Field::Label(value))
    }
    #[inline]
    pub fn text(self, key: &'static str, value: &str) -> Self {
        if !enabled() {
            return self;
        }
        self.add(
            key,
            Field::Text(value[..value.floor_char_boundary(128)].to_owned()),
        )
    }
    #[inline]
    pub fn flag(self, key: &'static str, value: bool) -> Self {
        self.add(key, Field::Flag(value))
    }
    #[inline]
    pub fn duration(self, key: &'static str, value: Duration) -> Self {
        self.num(key, value.as_micros().min(u64::MAX as u128) as u64)
    }
    #[inline]
    pub fn error(mut self) -> Self {
        self.level = 4;
        self
    }
    #[inline]
    pub fn warn(mut self) -> Self {
        self.level = 3;
        self
    }
    #[inline]
    pub fn debug(mut self) -> Self {
        self.level = 1;
        self
    }
    #[inline]
    pub fn detail(mut self) -> Self {
        self.level = 0;
        self.detail = true;
        self
    }
    #[inline]
    pub fn audit(mut self) -> Self {
        self.audit = true;
        self
    }
    fn priority(&self) -> bool {
        self.audit || self.component == "gateway" && self.name.starts_with("request.")
    }
    pub fn emit(mut self) {
        if !enabled() {
            return;
        }
        if let Some(h) = CURRENT.load().as_ref() {
            if self.level == 1 && h.threshold(self.component) > 1 && !self.detail {
                return;
            }
            self.ts = now_us();
            h.send(Command::Local(self));
        }
    }
    fn record(self, h: &Hub, trace: u128, export: bool) -> Record {
        let mut fields: serde_json::Map<String, Value> = self
            .fields
            .into_iter()
            .map(|(k, v)| {
                (
                    k.to_owned(),
                    match v {
                        Field::Label(s) => s.into(),
                        Field::Num(n) => n.into(),
                        Field::Float(f) => f.into(),
                        Field::Text(s) => s.into(),
                        Field::Flag(b) => b.into(),
                    },
                )
            })
            .collect();
        if self.audit {
            fields.insert("audit".into(), true.into());
        }
        if !export {
            fields.insert("flight".into(), true.into());
        }
        Record {
            timestamp_us: self.ts,
            instance: h.instance.clone(),
            source: h.source.clone(),
            sequence: h.seq.fetch_add(1, Relaxed),
            component: self.component.to_owned(),
            event: self.name.to_owned(),
            level: ["trace", "debug", "info", "warn", "error"][self.level as usize].to_owned(),
            request_id: if trace == 0 {
                String::new()
            } else {
                format!("{trace:032x}")
            },
            req_id: self.req.map(|r| r.to_string()).unwrap_or_default(),
            fields,
        }
    }
}

/// Holds the process subscription. Shutdown is bounded even with a stuck log sink.
pub struct Guard {
    worker: Option<thread::JoinHandle<()>>,
    hub: Option<Arc<Hub>>,
}
impl Guard {
    pub fn flush(&self) {
        if let Some(h) = &self.hub {
            let (tx, rx) = mpsc::sync_channel(1);
            if h.send(Command::Flush(tx)) {
                let _ = rx.recv_timeout(Duration::from_secs(2));
            }
        }
    }
}
fn join_until(t: thread::JoinHandle<()>, ms: u64) {
    let deadline = Instant::now() + Duration::from_millis(ms);
    while !t.is_finished() {
        if Instant::now() >= deadline {
            return;
        }
        thread::sleep(Duration::from_millis(2));
    }
    let _ = t.join();
}
impl Drop for Guard {
    fn drop(&mut self) {
        if let Some(h) = self.hub.take() {
            Event::new("service", "service.stopped").emit();
            OVERRIDE_UNTIL.store(0, Relaxed);
            INDEXED.store(false, Relaxed);
            RUNNING.store(false, Relaxed);
            h.stopping.store(true, Relaxed);
            if let Some(t) = self.worker.take() {
                join_until(t, 2000)
            }
            CURRENT.store(None);
        }
    }
}
static INSTALL: Mutex<()> = Mutex::new(());
pub fn start(cfg: Config, source: &str, export: Option<Export>) -> Result<Guard, String> {
    install(cfg, source, export, false, true)
}
pub fn forward(cfg: Config, source: &str, export: Export) -> Result<Guard, String> {
    install(cfg, source, Some(export), true, true)
}
/// For a standalone process without a query listener. Keep unselected stage events
/// compact until an incident requires them. Access summaries are always emitted.
pub fn console(cfg: Config, source: &str) -> Result<Guard, String> {
    install(cfg, source, None, false, false)
}
fn install(
    cfg: Config,
    source: &str,
    export: Option<Export>,
    forward: bool,
    indexed: bool,
) -> Result<Guard, String> {
    cfg.validate()?;
    if !cfg.enabled {
        return Ok(Guard {
            worker: None,
            hub: None,
        });
    }
    let _lock = INSTALL.lock();
    if CURRENT.load().is_some() {
        return Err("observability already active".into());
    }
    let (h, rx) = Hub::new(cfg, source, indexed, export.is_some());
    let writer = output::spawn(h.clone()).map_err(|e| e.to_string())?;
    let runner = h.clone();
    let worker = thread::Builder::new()
        .name("keel-observe".into())
        .spawn(move || {
            let mut w = Consumer::default();
            let mut last = Instant::now();
            let mut dropped = 0;
            let mut reported = Instant::now();
            loop {
                let mut batch = Vec::new();
                let mut flush = None;
                // Producers never wake a waiting receiver. Coalesce bursts without a syscall
                // from a latency-sensitive event loop for each handoff or progress update.
                if runner.pending.load(Relaxed) == 0 {
                    if runner.stopping.load(Relaxed) {
                        break;
                    }
                    thread::sleep(Duration::from_millis(2));
                }
                for command in rx.try_iter().take(128) {
                    runner.pending.fetch_sub(command.records(), Relaxed);
                    match command {
                        Command::Bind(req, trace) => w.bind(req, trace),
                        Command::Local(e) => w.local(&runner, e, &mut batch),
                        Command::Remote(rows) => {
                            for r in rows {
                                if r.event == "telemetry.metrics" {
                                    runner.metrics.receive(r);
                                } else {
                                    w.accept(&runner, r, &mut batch, false);
                                }
                            }
                        }
                        Command::Flush(tx) => {
                            flush = Some(tx);
                            break;
                        }
                    }
                    if batch.len() >= 128 {
                        break;
                    }
                }
                if last.elapsed() >= Duration::from_secs(5) {
                    last = Instant::now();
                    sources::collect();
                    if forward && let Some(send) = &export {
                        send(&runner.metrics.collect(&runner));
                    }
                    let stalled = runner
                        .store
                        .lock()
                        .stalled(now_us(), runner.cfg.stalled_request_ms);
                    for (id, stage) in stalled {
                        Event::new("observability", "incident")
                            .warn()
                            .trace(id)
                            .text("stage", &stage)
                            .label(
                                "error_code",
                                if stage == "visible_output" {
                                    "visible_output_stalled"
                                } else {
                                    "request_stalled"
                                },
                            )
                            .emit();
                    }
                }
                if reported.elapsed() >= Duration::from_secs(1) {
                    let lost = runner.dropped.load(Relaxed);
                    if lost > dropped {
                        Event::new("observability", "events.dropped")
                            .warn()
                            .num("count", lost - dropped)
                            .emit();
                        dropped = lost;
                    }
                    reported = Instant::now();
                }
                if !batch.is_empty() {
                    if let Some(send) = &export {
                        send(&batch);
                    }
                    if let Some((tx, _)) = &writer {
                        output::submit(tx, &runner, batch);
                    }
                }
                if let Some(tx) = flush {
                    let _ = tx.try_send(());
                }
            }
            if let Some((tx, t)) = writer {
                drop(tx);
                join_until(t, 500);
            }
        })
        .map_err(|e| e.to_string())?;
    metrics::reset();
    CURRENT.store(Some(h.clone()));
    INDEXED.store(indexed, Relaxed);
    RUNNING.store(true, Relaxed);
    Event::new("service", "service.started")
        .label("version", env!("CARGO_PKG_VERSION"))
        .emit();
    Ok(Guard {
        worker: Some(worker),
        hub: Some(h),
    })
}

#[derive(Default)]
struct Consumer {
    ids: HashMap<u64, u128>,
    fifo: VecDeque<(u64, u128)>,
    flight: VecDeque<(u128, Event)>,
}
impl Consumer {
    fn bind(&mut self, req: u64, id: u128) {
        if id == 0 {
            self.ids.remove(&req);
            return;
        }
        if self.ids.insert(req, id) == Some(id) {
            return;
        }
        self.fifo.push_back((req, id));
        if self.fifo.len() > 262144
            && let Some((old, trace)) = self.fifo.pop_front()
            && self.ids.get(&old) == Some(&trace)
        {
            self.ids.remove(&old);
        }
    }
    fn local(&mut self, h: &Hub, e: Event, batch: &mut Vec<Record>) {
        let id = if e.trace != 0 {
            e.trace
        } else {
            e.req.and_then(|r| self.ids.get(&r).copied()).unwrap_or(0)
        };
        let export =
            e.priority() || e.level >= h.threshold(e.component) || e.detail && h.sample(id);
        if !export && !e.detail {
            return;
        }
        if !h.indexed
            && id != 0
            && !e.priority()
            && e.level < 3
            && !h.sample(id)
            && h.threshold(e.component) >= 2
        {
            let cap = (h.cfg.memory_mb * 1024 * 1024 / 12800).clamp(32, 8192);
            if self.flight.len() >= cap {
                self.flight.pop_front();
            }
            self.flight.push_back((id, e));
            return;
        }
        let r = e.record(h, id, export);
        self.accept(h, r, batch, true)
    }
    fn accept(&mut self, h: &Hub, mut r: Record, batch: &mut Vec<Record>, local: bool) {
        h.received.fetch_add(1, Relaxed);
        if local {
            match r.event.as_str() {
                "stream.parse_rejected" => count("stream_parse_rejections_total", 1),
                "stream.retry_requested" => count("stream_retries_total", 1),
                "engine.retry_accepted" => count(
                    "stream_discarded_tokens_total",
                    r.fields
                        .get("discarded_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0),
                ),
                "incident"
                    if r.fields.get("error_code").and_then(Value::as_str)
                        == Some("visible_output_stalled") =>
                {
                    count("generation_visible_stalls_total", 1)
                }
                _ => {}
            }
        }
        if store::terminal(&r) {
            if [
                ("ttft_us", h.cfg.slow_ttft_ms),
                ("max_output_gap_us", h.cfg.slow_output_gap_ms),
                ("output_tail_us", h.cfg.slow_output_gap_ms),
            ]
            .iter()
            .any(|(key, ms)| {
                *ms != 0
                    && r.fields
                        .get(*key)
                        .and_then(Value::as_u64)
                        .is_some_and(|v| v > ms.saturating_mul(1000))
            }) {
                r.fields.insert("slow".into(), true.into());
            }
            if local {
                metrics::delivery(&r);
            }
        }
        if !h.indexed {
            if incident(&r)
                && !self.flight.is_empty()
                && let Ok(trace) = u128::from_str_radix(&r.request_id, 16)
            {
                let mut replay = Vec::new();
                for pos in (0..self.flight.len()).rev() {
                    if self.flight[pos].0 == trace
                        && let Some((_, ev)) = self.flight.remove(pos)
                    {
                        replay.push(ev.record(h, trace, true));
                        if replay.len() >= 64 {
                            break;
                        }
                    }
                }
                batch.extend(replay.into_iter().rev());
            }
            batch.push(r);
            return;
        }
        let mut store = h.store.lock();
        if r.event == "request.started" {
            r.fields.insert(
                "sampled".into(),
                h.sample(u128::from_str_radix(&r.request_id, 16).unwrap_or_default())
                    .into(),
            );
            if let Some(build) = option_env!("KEEL_BUILD_REVISION") {
                r.fields.insert("build_revision".into(), build.into());
            }
            if let Some(version) = option_env!("KEEL_MODEL_REVISION") {
                r.fields.insert("model_revision".into(), version.into());
            }
            r.fields
                .insert("runtime_revision".into(), store.journal.revision.into());
        }
        store.enrich(&mut r, &h.cfg);
        let r = Arc::new(r);
        let replay = store.insert(r.clone(), &h.cfg);
        drop(store);
        batch.extend(replay);
        if !r.fields.contains_key("flight")
            && (h.exporting || h.cfg.directory.is_some() || output::console(h, &r))
        {
            batch.push((*r).clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stalled_consumer_reserves_terminals_and_recovers_after_drain() {
        let (hub, rx) = Hub::new(
            Config {
                queue_capacity: 64,
                ..Config::default()
            },
            "master",
            true,
            false,
        );
        let warning = || Command::Local(Event::new("node", "pressure").warn());
        let terminal = || Command::Local(Event::new("gateway", "request.failed").warn());

        // Multiple producers race while the consumer makes no progress.
        thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for _ in 0..64 {
                        hub.send(Command::Local(Event::new("node", "progress")));
                    }
                });
            }
        });
        assert_eq!(hub.pending.load(Relaxed), 48);
        assert_eq!(hub.dropped.load(Relaxed), 512 - 48);
        assert!(!hub.send(Command::Remote(vec![Record::default(); 9])));
        assert!(hub.send(Command::Remote(vec![Record::default(); 7])));
        assert!(hub.send(warning()));
        assert!(!hub.send(warning()));
        assert!(!hub.send(Command::Bind(9, 1)));
        assert!(!hub.send(Command::Local(Event::new("gateway", "request.started"))));
        assert!(hub.send(Command::Local(Event::new("service", "change").audit())));
        let remote = Record {
            component: "gateway".into(),
            event: "request.completed".into(),
            ..Default::default()
        };
        assert!(hub.send(Command::Remote(vec![Record::default(), remote])));
        for _ in 0..5 {
            assert!(hub.send(terminal()));
        }
        assert_eq!(hub.pending.load(Relaxed), 64);
        assert!(!hub.send(terminal()));
        assert_eq!(hub.dropped.load(Relaxed), 512 - 48 + 9 + 4);
        for item in rx.try_iter() {
            hub.pending.fetch_sub(item.records(), Relaxed);
        }
        assert_eq!(hub.pending.load(Relaxed), 0);
        assert!(hub.send(warning()));
        drop(rx);
        assert!(!hub.send(terminal()));
        assert_eq!(hub.pending.load(Relaxed), 1);
    }

    #[test]
    fn summaries_retain_late_cleanup_and_recover_flight_context() {
        let sent = Arc::new(Mutex::new(Vec::new()));
        let out = sent.clone();
        let guard = start(
            Config {
                stderr: false,
                sample_ratio: 0.,
                ..Default::default()
            },
            "test",
            Some(Box::new(move |batch| out.lock().extend_from_slice(batch))),
        )
        .unwrap();
        let trace = new_id();
        bind(42, trace);
        Event::new("gateway", "request.started").trace(trace).emit();
        Event::new("router", "queue.wait")
            .req(42)
            .label("stage", "queue")
            .label("blocked_reason", "quota")
            .detail()
            .emit();
        Event::new("node", "prefill.started")
            .req(42)
            .label("stage", "prefill")
            .num("node", 3)
            .emit();
        guard.flush();
        let q = Query {
            view: View::Requests,
            node: "3".into(),
            active: true,
            ..Default::default()
        };
        let live = query(q.clone()).unwrap();
        assert_eq!(live.records.len(), 1);
        assert!(!live.records[0].fields.contains_key("blocked_reason"));
        assert!(!sent.lock().iter().any(|e| e.event == "queue.wait"));
        let h = guard.hub.as_ref().unwrap();
        assert_eq!(h.store.lock().stalled(now_us() + 5000, 1).len(), 1);
        Event::new("gateway", "request.failed")
            .trace(trace)
            .warn()
            .label("outcome", "failed")
            .num("total_us", 4000)
            .emit();
        Event::new("node", "lease.retired").req(42).emit();
        guard.flush();
        assert_eq!(h.store.lock().active_bytes, 0);
        // A full output slot leaves the charge for the pending packet intact.
        let (sink, pending) = mpsc::sync_channel(1);
        output::submit(&sink, h, vec![Record::default()]);
        output::submit(&sink, h, vec![Record::default(), Record::default()]);
        let (_, bytes) = pending.try_recv().unwrap();
        assert_eq!(h.output_bytes.swap(0, Relaxed), bytes);
        assert_eq!(h.output_dropped.load(Relaxed), 2);
        assert_eq!(h.writer_errors.load(Relaxed), 0);
        assert!(query(q).unwrap().records.is_empty());
        assert_eq!(
            sent.lock()
                .iter()
                .filter(|e| e.event == "queue.wait")
                .count(),
            1
        );
        let page = query(Query {
            view: View::Detail,
            request_id: format!("{trace:032x}"),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(page.records.len(), 5);
        assert_eq!(page.records.last().unwrap().event, "lease.retired");
        assert!(metrics().contains("keel_http_request_duration_seconds_count{source=\"test\"} 1"));
        tune(Tuning {
            request_id: Some(format!("{trace:032x}")),
            ..Default::default()
        })
        .unwrap();
        assert!(sampled(trace));
        apply_remote(Some((
            Tuning {
                sample_ratio: Some(1.),
                ..Default::default()
            },
            now_us() - 1,
        )));
        assert!(!sampled(trace));
        assert!(
            tune(Tuning {
                sample_ratio: Some(f64::NAN),
                ..Default::default()
            })
            .is_err()
        );
        drop(guard);
        assert!(!enabled());
    }
}
