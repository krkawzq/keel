//! Master-owned request history. No database I/O runs on a serving loop.
mod clickhouse;
mod spool;

pub use clickhouse::{ClickHouse, ClickHouseConfig};
use keel_observability::{Page, Query, Record, View};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use spool::Spool;
use std::path::PathBuf;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed},
    mpsc::{self, Receiver, SyncSender},
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Only closed failure categories can cross the telemetry boundary. Database
/// messages and query payloads can contain sensitive deployment details.
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BackendError {
    Transport,
    Unauthorized,
    Overloaded,
    Rejected,
    Encode,
    Decode,
    Limit,
    InvalidQuery,
    Internal,
}
impl std::fmt::Display for BackendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "history backend {self:?}")
    }
}
impl std::error::Error for BackendError {}

/// Implementations run on dedicated reader and writer threads. Inserts may be
/// replayed after ambiguous outcomes. Use a stable event identity and bounded I/O.
pub trait Backend: Send + Sync + 'static {
    /// Stable destination identity for isolating disk queues. Exclude credentials.
    fn destination(&self) -> String;
    fn insert(&self, records: &[Record]) -> Result<(), BackendError>;
    fn query(&self, query: &Query) -> Result<Page, BackendError>;
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct Options {
    pub spool_dir: Option<PathBuf>,
    pub spool_bytes: u64,
    pub batch_size: usize,
    pub flush_ms: u64,
    pub queue_batches: usize,
    pub query_capacity: usize,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            spool_dir: None,
            spool_bytes: 1 << 30,
            batch_size: 1024,
            flush_ms: 500,
            queue_batches: 32,
            query_capacity: 16,
        }
    }
}
impl Options {
    pub fn validate(&self) -> Result<(), String> {
        if !(1..=8192).contains(&self.batch_size)
            || !(1..=1024).contains(&self.queue_batches)
            || !(1..=256).contains(&self.query_capacity)
            || !(1..=60_000).contains(&self.flush_ms)
            || (self.spool_dir.is_some() && self.spool_bytes == 0)
        {
            return Err("invalid history queue, batch, spool or flush limit".into());
        }
        Ok(())
    }
}

#[derive(Default)]
struct Stats {
    available_batches: AtomicUsize,
    queued_bytes: AtomicU64,
    written: AtomicU64,
    dropped: AtomicU64,
    pending_disk_bytes: AtomicU64,
    last_success_us: AtomicU64,
    write_errors: AtomicU64,
    read_errors: AtomicU64,
    last_write_error: Mutex<Option<BackendError>>,
    last_read_error: Mutex<Option<BackendError>>,
    spool_errors: AtomicU64,
    read_rejections: AtomicU64,
    stopping: AtomicBool,
}

const QUEUE_BYTES: u64 = 64 << 20;
const BATCH_BYTES: u64 = 2 << 20;
const RECORD_BYTES: usize = 64 << 10;

type Reply = Result<Page, String>;
type ReadJob = (Instant, Query, SyncSender<Reply>);
pub struct History {
    write: Option<SyncSender<(Vec<Record>, u64)>>,
    read: Option<SyncSender<ReadJob>>,
    writer: JoinHandle<()>,
    reader: JoinHandle<()>,
    stats: Arc<Stats>,
}
impl History {
    pub fn start(backend: Arc<dyn Backend>, options: Options) -> Result<Self, String> {
        options.validate()?;
        let spool = options
            .spool_dir
            .as_ref()
            .map(|dir| Spool::open(dir, options.spool_bytes, &backend.destination()))
            .transpose()
            .map_err(|_| "cannot open history spool, check path, lock, size and destination")?;
        let stats = Arc::new(Stats {
            available_batches: AtomicUsize::new(options.queue_batches),
            ..Default::default()
        });
        let (write, incoming) = mpsc::sync_channel(options.queue_batches);
        let (read, queries) = mpsc::sync_channel::<ReadJob>(options.query_capacity);
        let s = stats.clone();
        let db = backend.clone();
        let reader = thread::Builder::new()
            .name("history-read".into())
            .spawn(move || {
                for (queued, query, reply) in queries {
                    if s.stopping.load(Relaxed) {
                        break;
                    }
                    if queued.elapsed() >= Duration::from_secs(3) {
                        s.read_rejections.fetch_add(1, Relaxed);
                        let _ = reply.try_send(Err("history query expired".into()));
                        continue;
                    }
                    let result = db.query(&query).map_err(|err| {
                        *s.last_read_error.lock().unwrap() = Some(err);
                        s.read_errors.fetch_add(1, Relaxed);
                        String::from("history query failed")
                    });
                    let _ = reply.try_send(result);
                }
            })
            .map_err(|e| e.to_string())?;
        let s = stats.clone();
        let writer = thread::Builder::new()
            .name("history-write".into())
            .spawn(move || writer_loop(backend, incoming, options, spool, s))
            .map_err(|e| e.to_string())?;
        Ok(Self {
            write: Some(write),
            read: Some(read),
            reader,
            writer,
            stats,
        })
    }

    /// Called by the local event collector. Backlog is bounded by count and
    /// estimated heap use before cloning any data for the persistence thread.
    pub fn submit(&self, records: &[Record]) {
        let mut pending = Vec::new();
        let mut bytes = 0;
        for (index, r) in records.iter().enumerate() {
            let Some(size) = charge(r) else {
                self.stats.dropped.fetch_add(1, Relaxed);
                continue;
            };
            if bytes + size > BATCH_BYTES || pending.len() >= 1024 {
                self.enqueue(std::mem::take(&mut pending), bytes);
                bytes = 0;
            }
            if self
                .stats
                .queued_bytes
                .fetch_update(Relaxed, Relaxed, |prev| {
                    (prev + size <= QUEUE_BYTES).then_some(prev + size)
                })
                .is_err()
            {
                self.stats.dropped.fetch_add(1, Relaxed);
                continue;
            }
            // Reserve a channel slot before cloning the first record. If the
            // writer is stalled, shed the remainder of this submission at once.
            if pending.is_empty()
                && self
                    .stats
                    .available_batches
                    .fetch_update(Relaxed, Relaxed, |n| n.checked_sub(1))
                    .is_err()
            {
                self.stats.queued_bytes.fetch_sub(size, Relaxed);
                self.stats
                    .dropped
                    .fetch_add((records.len() - index) as u64, Relaxed);
                return;
            }
            bytes += size;
            pending.push(r.clone());
        }
        if !pending.is_empty() {
            self.enqueue(pending, bytes);
        }
    }
    fn enqueue(&self, batch: Vec<Record>, bytes: u64) {
        let count = batch.len() as u64;
        if self
            .write
            .as_ref()
            .unwrap()
            .try_send((batch, bytes))
            .is_err()
        {
            self.stats.queued_bytes.fetch_sub(bytes, Relaxed);
            self.stats.available_batches.fetch_add(1, Relaxed);
            self.stats.dropped.fetch_add(count, Relaxed);
        }
    }
    pub fn query(&self, mut q: Query) -> Result<Receiver<Reply>, String> {
        if q.limit == 0 {
            q.limit = 100;
        }
        validate_query(&q)?;
        let (tx, rx) = mpsc::sync_channel(1);
        self.read
            .as_ref()
            .unwrap()
            .try_send((Instant::now(), q, tx))
            .map_err(|_| {
                self.stats.read_rejections.fetch_add(1, Relaxed);
                "history reader busy"
            })?;
        Ok(rx)
    }
    pub fn stats(&self) -> Value {
        let s = &self.stats;
        json!({
            "written":s.written.load(Relaxed),
            "last_success_us":s.last_success_us.load(Relaxed),
            "dropped":s.dropped.load(Relaxed),
            "queued_bytes":s.queued_bytes.load(Relaxed),
            "pending_disk_bytes":s.pending_disk_bytes.load(Relaxed),
            "write_errors":s.write_errors.load(Relaxed),
            "read_errors":s.read_errors.load(Relaxed),
            "last_read_error":*s.last_read_error.lock().unwrap(),
            "last_write_error":*s.last_write_error.lock().unwrap(),
            "spool_errors":s.spool_errors.load(Relaxed),
            "read_rejections":s.read_rejections.load(Relaxed),
            "reader_alive":!self.reader.is_finished(),
            "writer_alive":!self.writer.is_finished(),
        })
    }
}

impl Drop for History {
    fn drop(&mut self) {
        self.stats.stopping.store(true, Relaxed);
        self.read.take();
        self.write.take();
        let deadline = Instant::now() + Duration::from_secs(4);
        while (!self.writer.is_finished() || !self.reader.is_finished())
            && Instant::now() < deadline
        {
            thread::sleep(Duration::from_millis(5));
        }
    }
}

fn validate_query(q: &Query) -> Result<(), String> {
    if q.active
        || !q.node.is_empty()
        || q.stalled_for_us > 0
        || q.filters.iter().any(|(k, v)| {
            !keel_observability::filter_key(k)
                || v.len() > 128
                || (k.starts_with("min_") && v.parse::<u64>().is_err())
        })
        || q.cursor
            .as_ref()
            .is_some_and(|(_, _, s)| s.len() != 32 || !s.bytes().all(|b| b.is_ascii_hexdigit()))
        || q.limit > 1000
        || (q.view == View::Detail && q.request_id.is_empty())
        || [
            &q.model,
            &q.tier,
            &q.stage,
            &q.component,
            &q.event,
            &q.outcome,
            &q.request_id,
            &q.level,
        ]
        .iter()
        .any(|v| v.len() > 256)
    {
        return Err("invalid history query (live requests require memory)".into());
    }
    Ok(())
}

fn charge(r: &Record) -> Option<u64> {
    let mut n = 512
        + r.instance.len()
        + r.source.len()
        + r.request_id.len()
        + r.req_id.len()
        + r.component.len()
        + r.event.len()
        + r.level.len();
    for (key, value) in &r.fields {
        n += 192
            + key.len()
            + match value {
                Value::String(v) => v.len(),
                Value::Array(_) | Value::Object(_) => return None,
                Value::Number(_) => 32,
                _ => 0,
            };
    }
    (n <= RECORD_BYTES).then_some(n as u64)
}

struct Writer {
    backend: Arc<dyn Backend>,
    spool: Option<Spool>,
    retry: Instant,
    delay: Duration,
    stats: Arc<Stats>,
    failed: Vec<Record>,
}
impl Writer {
    fn pending(&self) -> bool {
        !self.failed.is_empty() || self.spool.as_ref().is_some_and(|s| !s.empty())
    }
    fn postpone(&mut self) {
        self.retry = Instant::now() + self.delay;
        self.delay = (self.delay * 2).min(Duration::from_secs(30));
    }
    fn send(&mut self, batch: &[Record]) -> bool {
        if let Err(err) = self.backend.insert(batch) {
            *self.stats.last_write_error.lock().unwrap() = Some(err);
            self.stats.write_errors.fetch_add(1, Relaxed);
            self.postpone();
            false
        } else {
            self.stats.last_success_us.store(
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_micros() as u64,
                Relaxed,
            );
            self.stats.written.fetch_add(batch.len() as u64, Relaxed);
            self.retry = Instant::now();
            self.delay = Duration::from_millis(250);
            true
        }
    }
    fn submit(&mut self, batch: Vec<Record>) {
        // During shutdown the spool can drain local work without waiting for
        // multiple database timeouts. The next master replays those packets.
        let stopping = self.stats.stopping.load(Relaxed) && self.spool.is_some();
        if !stopping && !self.pending() && self.retry <= Instant::now() && self.send(&batch) {
            return;
        }
        if let Some(spool) = &mut self.spool {
            if spool.push(&batch).is_ok() {
                self.stats.pending_disk_bytes.store(spool.bytes(), Relaxed);
                return;
            }
            self.stats.spool_errors.fetch_add(1, Relaxed);
        } else if self.failed.is_empty() {
            self.failed = batch;
            return;
        }
        self.stats.dropped.fetch_add(batch.len() as u64, Relaxed);
    }
    fn replay(&mut self) {
        if !self.failed.is_empty() {
            let failed = std::mem::take(&mut self.failed);
            if !self.send(&failed) {
                self.failed = failed;
            }
            return;
        }
        let Some(spool) = self.spool.as_mut() else {
            return;
        };
        match spool.peek() {
            Ok(Some(batch)) => {
                if self.send(&batch) && self.spool.as_mut().unwrap().pop().is_err() {
                    self.stats.spool_errors.fetch_add(1, Relaxed);
                    self.postpone();
                }
            }
            Ok(None) => {}
            Err(_) => {
                self.stats.spool_errors.fetch_add(1, Relaxed);
                self.postpone();
            }
        }
        self.stats
            .pending_disk_bytes
            .store(self.spool.as_ref().unwrap().bytes(), Relaxed);
    }
}

fn writer_loop(
    backend: Arc<dyn Backend>,
    incoming: Receiver<(Vec<Record>, u64)>,
    options: Options,
    spool: Option<Spool>,
    stats: Arc<Stats>,
) {
    stats
        .pending_disk_bytes
        .store(spool.as_ref().map_or(0, Spool::bytes), Relaxed);
    let mut writer = Writer {
        backend,
        spool,
        retry: Instant::now(),
        delay: Duration::from_millis(250),
        stats,
        failed: Vec::new(),
    };
    let interval = Duration::from_millis(options.flush_ms);
    let mut deadline = Instant::now() + interval;
    let mut pending = Vec::new();
    let mut bytes = 0;
    loop {
        if writer.pending()
            && Instant::now() >= writer.retry
            && !writer.stats.stopping.load(Relaxed)
        {
            writer.replay();
        }
        let until = if writer.pending() {
            writer.retry.min(deadline)
        } else {
            deadline
        };
        let done = match incoming.recv_timeout(until.saturating_duration_since(Instant::now())) {
            Ok((batch, size)) => {
                writer.stats.queued_bytes.fetch_sub(size, Relaxed);
                writer.stats.available_batches.fetch_add(1, Relaxed);
                for r in batch {
                    let n = charge(&r).unwrap();
                    if !pending.is_empty() && bytes + n > BATCH_BYTES {
                        writer.submit(std::mem::take(&mut pending));
                        bytes = 0;
                    }
                    bytes += n;
                    pending.push(r);
                    if pending.len() >= options.batch_size {
                        writer.submit(std::mem::take(&mut pending));
                        bytes = 0;
                    }
                }
                false
            }
            Err(mpsc::RecvTimeoutError::Timeout) => false,
            Err(mpsc::RecvTimeoutError::Disconnected) => true,
        };
        if done || Instant::now() >= deadline {
            if !pending.is_empty() {
                writer.submit(std::mem::take(&mut pending));
                bytes = 0;
            }
            deadline = Instant::now() + interval;
        }
        if done {
            writer
                .stats
                .dropped
                .fetch_add(writer.failed.len() as u64, Relaxed);
            break;
        }
    }
}
