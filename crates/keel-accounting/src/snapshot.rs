//! Offline history transfer. The file contains only stable domain names,
//! partition keys, timestamps and chained prefix keys in LRU order.
use super::*;
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

const MAGIC: &[u8] = b"KEEL-HISTORY\0";
const FORMAT_VERSION: u32 = 1;
const MAX_HEADER: usize = 1 << 20;

#[derive(Default, Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SnapshotConfig {
    /// Required input when specified. Missing or corrupt files stop startup.
    pub load: Option<PathBuf>,
    /// Destination published atomically on a clean, drained shutdown.
    pub save: Option<PathBuf>,
    /// An optional subset of named domains to export.
    pub domains: Option<Vec<String>>,
}

impl SnapshotConfig {
    pub fn validate(&self, domains: &BTreeMap<String, DomainLimits>) -> Result<(), String> {
        if self
            .load
            .iter()
            .chain(&self.save)
            .any(|p| p.file_name().is_none())
        {
            return Err("history snapshot requires a file path".into());
        }
        if let Some(selection) = &self.domains {
            if self.save.is_none()
                || selection.is_empty()
                || selection.iter().any(|d| !domains.contains_key(d))
            {
                return Err(
                    "snapshot.domains requires save and a nonempty selection of declared domains"
                        .into(),
                );
            }
            if self.load.is_some() && self.load == self.save {
                return Err("use a separate destination for a filtered snapshot".into());
            }
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    codec: String,
    key_namespace: String,
    domains: Vec<String>,
    saved_ms: u64,
}

/// A compact, self-delimiting key codec for persisted partitions.
/// Only snapshot operations require this trait. Give each encoding a
/// distinct tag, including for differently shaped application keys.
pub trait SnapshotKey: Copy + Eq + Hash {
    fn codec() -> String;
    fn write(self, out: &mut impl Write) -> io::Result<()>;
    fn read(input: &mut impl Read) -> io::Result<Self>;
}

macro_rules! integer_key {
    ($($t:ty),*) => {$(
        impl SnapshotKey for $t {
            fn codec() -> String { stringify!($t).into() }
            fn write(self, out: &mut impl Write) -> io::Result<()> {
                out.write_all(&self.to_le_bytes())
            }
            fn read(input: &mut impl Read) -> io::Result<Self> {
                let mut raw = [0; size_of::<Self>()];
                input.read_exact(&mut raw)?;
                Ok(Self::from_le_bytes(raw))
            }
        }
    )*}
}
integer_key!(u8, u16, u32, u64, u128);

impl<const N: usize> SnapshotKey for [u8; N] {
    fn codec() -> String {
        format!("bytes-{N}")
    }
    fn write(self, out: &mut impl Write) -> io::Result<()> {
        out.write_all(&self)
    }
    fn read(input: &mut impl Read) -> io::Result<Self> {
        let mut raw = [0; N];
        input.read_exact(&mut raw)?;
        Ok(raw)
    }
}

impl SnapshotKey for () {
    fn codec() -> String {
        "unit".into()
    }
    fn write(self, _: &mut impl Write) -> io::Result<()> {
        Ok(())
    }
    fn read(_: &mut impl Read) -> io::Result<Self> {
        Ok(())
    }
}

impl<P: SnapshotKey> SnapshotKey for Option<P> {
    fn codec() -> String {
        format!("optional-{}", P::codec())
    }
    fn write(self, out: &mut impl Write) -> io::Result<()> {
        out.write_all(&[u8::from(self.is_some())])?;
        if let Some(part) = self {
            part.write(out)?;
        }
        Ok(())
    }
    fn read(input: &mut impl Read) -> io::Result<Self> {
        let mut tag = [0];
        input.read_exact(&mut tag)?;
        match tag[0] {
            0 => Ok(None),
            1 => Ok(Some(P::read(input)?)),
            _ => Err(bad("invalid history partition")),
        }
    }
}

fn bad(reason: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason)
}

// Hash the decoded span only. Prefetched checksum bytes stay outside the digest.
struct Hashed<T>(T, Sha256);
type RestoredDomain<P> = (usize, HistoryIndex<P>, u64, u64);
impl<T: Write> Write for Hashed<T> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let n = self.0.write(data)?;
        self.1.update(&data[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}
impl<T: Read> Read for Hashed<T> {
    fn read(&mut self, data: &mut [u8]) -> io::Result<usize> {
        let n = self.0.read(data)?;
        self.1.update(&data[..n]);
        Ok(n)
    }
}

impl<P: SnapshotKey, C: Clock> HistoryStore<P, C> {
    /// Drain deferred reclamation, then stream the selected domains in
    /// stable order. None includes the default domain and all named domains.
    pub fn write_snapshot(
        &mut self,
        out: impl Write,
        selection: Option<&[String]>,
    ) -> io::Result<IndexSize> {
        if let Some(names) = selection
            && (names.is_empty() || names.iter().any(|n| !self.domains.contains_key(n)))
        {
            return Err(bad("expected a nonempty selection of declared domains"));
        }
        self.settle_limits();
        let mut writer = BufWriter::with_capacity(256 * 1024, Hashed(out, Sha256::new()));
        let size = self.write_data(&mut writer, selection)?;
        let Hashed(mut out, hash) = writer.into_inner().map_err(|e| e.into_error())?;
        out.write_all(&hash.finalize())?;
        out.flush()?;
        Ok(size)
    }

    /// Write a mode-0600 temporary file, then durably replace the destination.
    pub fn save_file(
        &mut self,
        path: &Path,
        selection: Option<&[String]>,
    ) -> io::Result<IndexSize> {
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let (temp, file) = loop {
            let nonce = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let temp = dir.join(format!(
                ".keel-history-{}-{}-{nonce}.tmp",
                std::process::id(),
                self.now()
            ));
            match OpenOptions::new()
                .create_new(true)
                .write(true)
                .mode(0o600)
                .open(&temp)
            {
                Ok(file) => break (temp, file),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        };
        let result = (|| {
            let size = self.write_snapshot(&file, selection)?;
            file.sync_all()?;
            fs::rename(&temp, path)?;
            File::open(dir)?.sync_all()?;
            Ok(size)
        })();
        if result.is_err() {
            let _ = fs::remove_file(&temp);
        }
        result
    }

    fn write_data(
        &self,
        out: &mut impl Write,
        selection: Option<&[String]>,
    ) -> io::Result<IndexSize> {
        let saved_ms = self.now();
        let selected: Vec<_> = self
            .history
            .iter()
            .filter(|h| {
                selection.is_none_or(|sel| {
                    h.stats
                        .domain
                        .as_ref()
                        .is_some_and(|name| sel.contains(name))
                })
            })
            .collect();
        let domains = selected
            .iter()
            .map(|h| h.stats.domain.clone().unwrap_or_default())
            .collect();
        let header = serde_json::to_vec(&Header {
            codec: P::codec(),
            key_namespace: self.config.key_namespace.clone(),
            domains,
            saved_ms,
        })?;
        if header.len() > MAX_HEADER {
            return Err(bad("history header too large"));
        }
        out.write_all(MAGIC)?;
        out.write_all(&FORMAT_VERSION.to_le_bytes())?;
        out.write_all(&(header.len() as u32).to_le_bytes())?;
        out.write_all(&header)?;
        let mut size = IndexSize::default();
        for h in selected {
            let cutoff = saved_ms.saturating_sub(h.policy.retention_ms);
            let wrote = h.index.write_snapshot(
                out,
                |_, stamp| stamp >= cutoff,
                |out, partition, stamp| {
                    partition.write(out)?;
                    out.write_all(&stamp.to_le_bytes())
                },
            )?;
            size.records += wrote.records;
            size.pages += wrote.pages;
        }
        Ok(size)
    }

    pub fn load_file(&mut self, path: &Path) -> io::Result<IndexSize> {
        let file = File::open(path)?;
        if !file.metadata()?.is_file() {
            return Err(bad("expected a regular history file"));
        }
        self.read_snapshot(file)
    }

    /// Fully validate a finite input stream before populating an empty store.
    /// A failed restore leaves the destination unchanged.
    pub fn read_snapshot(&mut self, input: impl Read) -> io::Result<IndexSize> {
        if self.history.iter().any(|h| {
            h.index.size().records != 0 || h.journal.is_some() || h.index.prefix_copy_active()
        }) {
            return Err(bad("restore requires an empty history"));
        }
        let mut reader = Hashed(BufReader::with_capacity(256 * 1024, input), Sha256::new());
        let mut histories = self.read_data(&mut reader)?;
        let Hashed(mut input, digest) = reader;
        let mut expected = [0; 32];
        input.read_exact(&mut expected)?;
        if expected[..] != digest.finalize()[..] || input.read(&mut [0])? != 0 {
            return Err(bad("invalid history checksum or trailing bytes"));
        }
        let mut total = IndexSize::default();
        let now = self.now();
        for (id, mut index, bytes, ms) in histories.drain(..) {
            self.change(id, |h| {
                let cutoff = now.saturating_sub(h.policy.retention_ms);
                index.sweep(h.policy.limit, u32::MAX, |stamp| stamp >= cutoff);
                let limits = h.policy.scope_limit;
                let over: Vec<_> = index
                    .scopes()
                    .filter(|&s| {
                        let size = index.scope_size(s);
                        size.records > limits.records || size.pages > limits.pages
                    })
                    .collect();
                for part in over {
                    index.trim(part, limits, |_| true);
                }
                total.pages += index.size().pages;
                total.records += index.size().records;
                h.stats.restored_bytes = bytes;
                h.stats.restored_pages = index.size().pages;
                h.stats.restore_ms = ms;
                h.index = index;
            });
        }
        Ok(total)
    }

    fn read_data(&self, input: &mut impl Read) -> io::Result<Vec<RestoredDomain<P>>> {
        fn take<const N: usize>(r: &mut impl Read) -> io::Result<[u8; N]> {
            let mut buf = [0; N];
            r.read_exact(&mut buf)?;
            Ok(buf)
        }
        if take::<{ MAGIC.len() }>(input)? != MAGIC {
            return Err(bad("invalid history signature"));
        }
        if u32::from_le_bytes(take(input)?) != FORMAT_VERSION {
            return Err(bad("unsupported history version"));
        }
        let len = u32::from_le_bytes(take(input)?) as usize;
        if len > MAX_HEADER {
            return Err(bad("history header too large"));
        }
        let mut raw = vec![0; len];
        input.read_exact(&mut raw)?;
        let header: Header = serde_json::from_slice(&raw)?;
        if header.codec != P::codec() || header.key_namespace != self.config.key_namespace {
            return Err(bad("history key namespace or partition codec mismatch"));
        }
        if header.saved_ms > self.now() {
            return Err(bad("history is in the future, check the host clock"));
        }
        let mut seen = std::collections::HashSet::new();
        let mut limit = IndexSize {
            records: self.config.limits.max_records,
            pages: self.config.limits.max_pages,
        };
        let mut bytes_left = self.config.limits.max_bytes.unwrap_or(usize::MAX);
        let mut restored = Vec::new();
        for name in header.domains {
            let id = self
                .domain_id((!name.is_empty()).then_some(name.as_str()))
                .map_err(|_| bad("unknown history domain"))?;
            if !seen.insert(id) {
                return Err(bad("duplicate history domain"));
            }
            let start = Instant::now();
            let mut previous = header.saved_ms;
            let mut stream = input.by_ref().take(u64::MAX);
            let policy = self.history[id].policy;
            let capacity = IndexSize {
                records: limit.records.min(policy.limit.records),
                pages: limit.pages.min(policy.limit.pages),
            };
            let index = HistoryIndex::read_snapshot_bounded(
                &mut stream,
                capacity,
                bytes_left.min(policy.bytes),
                |r| {
                    let part = P::read(r)?;
                    let stamp = u64::from_le_bytes(take(r)?);
                    if stamp > previous {
                        return Err(bad("history timestamps out of order"));
                    }
                    previous = stamp;
                    Ok((part, stamp))
                },
            )?;
            let size = index.size();
            limit.records -= size.records;
            limit.pages -= size.pages;
            bytes_left = bytes_left.saturating_sub(index.active_bytes());
            let bytes = u64::MAX - stream.limit();
            restored.push((id, index, bytes, start.elapsed().as_millis() as u64));
        }
        Ok(restored)
    }
}
