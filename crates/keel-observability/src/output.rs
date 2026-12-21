//! A stalled log destination cannot hold up registry updates or telemetry forwarding.
use super::*;
use std::{
    fs::{self, File, OpenOptions},
    io::{self, BufWriter, Write},
    os::unix::fs::OpenOptionsExt,
};

pub struct Writer {
    cfg: Config,
    base: PathBuf,
    stream: Option<BufWriter<File>>,
    bytes: u64,
}
impl Writer {
    pub fn new(cfg: Config, source: &str) -> Self {
        let mut base = cfg.directory.clone().unwrap_or_default();
        let safe: String = source
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .take(80)
            .collect();
        base.push(format!("keel-{safe}"));
        Self {
            cfg,
            base,
            stream: None,
            bytes: 0,
        }
    }
    fn path(&self, n: usize) -> PathBuf {
        self.base.with_extension(format!("{n}.log"))
    }
    fn file(&mut self, line: &[u8]) -> io::Result<()> {
        if line.len() as u64 > self.cfg.file_size_mb * 1024 * 1024 {
            return Err(io::ErrorKind::InvalidData.into());
        }
        if self.stream.is_none() {
            fs::create_dir_all(self.base.parent().unwrap())?;
            let f = OpenOptions::new()
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW)
                .append(true)
                .create(true)
                .open(self.path(0))?;
            self.bytes = f.metadata()?.len();
            self.stream = Some(BufWriter::new(f));
        }
        if self.bytes + line.len() as u64 > self.cfg.file_size_mb * 1024 * 1024 {
            self.stream.take().unwrap().flush()?;
            if self.cfg.max_files == 1 {
                fs::remove_file(self.path(0))?
            }
            for n in (1..self.cfg.max_files).rev() {
                match fs::rename(self.path(n - 1), self.path(n)) {
                    Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
                    _ => {}
                }
            }
            return self.file(line);
        }
        self.stream.as_mut().unwrap().write_all(line)?;
        self.bytes += line.len() as u64;
        Ok(())
    }
    fn batch(&mut self, batch: &[Record], h: &Hub) {
        let started = Instant::now();
        let mut buf = Vec::new();
        for r in batch {
            // Detailed stage events remain available through the registry and history.
            // The default console carries access summaries and exceptional transitions.
            let console = console(h, r);
            if !console && self.cfg.directory.is_none() {
                continue;
            }
            let begin = buf.len();
            if self.cfg.format == "text" {
                let _ = writeln!(
                    buf,
                    "{} {} {} {} {} {} {}",
                    r.timestamp_us,
                    r.level,
                    r.source.escape_default(),
                    r.component,
                    r.event,
                    r.request_id,
                    serde_json::to_string(&r.fields).unwrap_or_default()
                );
            } else {
                if serde_json::to_writer(&mut buf, r).is_err() {
                    continue;
                }
                buf.push(b'\n');
            }
            if self.cfg.directory.is_some() && self.file(&buf[begin..]).is_err() {
                self.stream = None;
                h.writer_errors.fetch_add(1, Relaxed);
            }
            if !console {
                buf.truncate(begin);
            }
        }
        let micros = |start: Instant| start.elapsed().as_micros() as u64;
        h.loss.batches.fetch_add(1, Relaxed);
        h.loss.file_us.fetch_add(micros(started), Relaxed);
        let stderr = Instant::now();
        if self.cfg.stderr && !buf.is_empty() && io::stderr().write_all(&buf).is_err() {
            h.writer_errors.fetch_add(1, Relaxed);
        }
        h.loss.stderr_us.fetch_add(micros(stderr), Relaxed);
        let flush = Instant::now();
        if self.stream.as_mut().is_some_and(|s| s.flush().is_err()) {
            self.stream = None;
            h.writer_errors.fetch_add(1, Relaxed);
        }
        h.loss.flush_us.fetch_add(micros(flush), Relaxed);
    }
}
// A burst can contain many small batches. Charge actual record sizes and
// keep a separate slot bound so a stalled destination cannot exhaust memory.
const OUTPUT_BUDGET: usize = 32 << 20;
type Packet = (Vec<Record>, usize);
type OutputThread = (SyncSender<Packet>, thread::JoinHandle<()>);

pub(super) fn submit(tx: &SyncSender<Packet>, h: &Hub, mut batch: Vec<Record>) {
    if h.cfg.directory.is_none() {
        batch.retain(|r| console(h, r));
    }
    if batch.is_empty() {
        return;
    }
    let bytes =
        batch.capacity() * size_of::<Record>() + batch.iter().map(store::cost).sum::<usize>();
    let count = batch.len() as u64;
    if h.output_bytes.fetch_add(bytes, Relaxed) <= OUTPUT_BUDGET.saturating_sub(bytes)
        && bytes <= OUTPUT_BUDGET
    {
        match tx.try_send((batch, bytes)) {
            Ok(()) => return,
            Err(e) => {
                batch = match e {
                    mpsc::TrySendError::Full((v, _)) | mpsc::TrySendError::Disconnected((v, _)) => {
                        v
                    }
                };
                h.loss.slots.fetch_add(count, Relaxed);
            }
        }
    } else {
        h.loss.capacity.fetch_add(count, Relaxed);
    }
    h.loss.last_us.store(now_us(), Relaxed);
    h.loss
        .terminals
        .fetch_add(batch.iter().filter(|r| terminal(r)).count() as u64, Relaxed);
    h.loss
        .incidents
        .fetch_add(batch.iter().filter(|r| incident(r)).count() as u64, Relaxed);
    h.output_bytes.fetch_sub(bytes, Relaxed);
    h.output_dropped.fetch_add(count, Relaxed);
}

pub fn spawn(h: Arc<Hub>) -> io::Result<Option<OutputThread>> {
    if !h.cfg.stderr && h.cfg.directory.is_none() {
        return Ok(None);
    }
    let (tx, rx) = mpsc::sync_channel::<Packet>(2048);
    let t = thread::Builder::new()
        .name("keel-log-output".into())
        .spawn(move || {
            let mut w = Writer::new(h.cfg.clone(), &h.source);
            while let Ok((batch, bytes)) = rx.recv() {
                w.batch(&batch, &h);
                h.output_bytes.fetch_sub(bytes, Relaxed);
            }
        })?;
    Ok(Some((tx, t)))
}

pub(super) fn console(h: &Hub, r: &Record) -> bool {
    !h.indexed
        || h.threshold(&r.component) <= 1
        || r.request_id.is_empty()
        || terminal(r)
        || r.event == "request.started"
        || incident(r)
}

#[derive(Default)]
pub(super) struct Loss {
    last_us: AtomicU64,
    capacity: AtomicU64,
    slots: AtomicU64,
    terminals: AtomicU64,
    incidents: AtomicU64,
    file_us: AtomicU64,
    stderr_us: AtomicU64,
    flush_us: AtomicU64,
    batches: AtomicU64,
}
impl Loss {
    pub fn snapshot(&self) -> Value {
        json!({
            "last_output_drop_us":self.last_us.load(Relaxed),
            "byte_limit":self.capacity.load(Relaxed),
            "channel":self.slots.load(Relaxed),
            "terminals":self.terminals.load(Relaxed),
            "incidents":self.incidents.load(Relaxed),
            "file_us":self.file_us.load(Relaxed),
            "stderr_us":self.stderr_us.load(Relaxed),
            "flush_us":self.flush_us.load(Relaxed),
            "batches":self.batches.load(Relaxed)
        })
    }
}
