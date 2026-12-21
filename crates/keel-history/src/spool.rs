//! One private directory per master and destination. Acknowledged batches are
//! removed only after insert succeeds. Unknown files are never replayed.
use keel_observability::Record;
use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Error, ErrorKind, Read, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

const MAX_FILES: usize = 16384;
const MAX_PACKET: u64 = 16 << 20;

pub(super) struct Spool {
    dir: PathBuf,
    _lock: File,
    pending: BTreeSet<u64>,
    next: u64,
    bytes: u64,
    quarantined: usize,
    limit: u64,
}
fn file(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
}
fn invalid() -> Error {
    Error::from(ErrorKind::InvalidData)
}

impl Spool {
    pub fn open(dir: &Path, limit: u64, destination: &str) -> io::Result<Self> {
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)?;
        let meta = fs::symlink_metadata(dir)?;
        // SAFETY: geteuid takes no arguments and has no memory preconditions.
        if !meta.is_dir() || meta.mode() & 0o077 != 0 || meta.uid() != unsafe { libc::geteuid() } {
            return Err(Error::from(ErrorKind::PermissionDenied));
        }
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .custom_flags(libc::O_NOFOLLOW)
            .mode(0o600)
            .open(dir.join(".lock"))?;
        lock.try_lock()?;
        let metadata = dir.join("destination");
        let mut pending = BTreeSet::new();
        let mut bytes = 0;
        let mut next = 1;
        let mut quarantined = 0;
        let mut interrupted = false;
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let name = name.to_str().ok_or_else(invalid)?;
            if !entry.file_type()?.is_file() {
                return Err(invalid());
            }
            if matches!(name, ".lock" | "destination") {
                continue;
            }
            if name == ".pending" {
                interrupted = true;
                continue;
            }
            let (id, kind) = name.split_once('.').ok_or_else(invalid)?;
            if id.len() != 20 || !id.bytes().all(|c| c.is_ascii_digit()) {
                return Err(invalid());
            }
            let id = id.parse::<u64>().map_err(|_| invalid())?;
            next = next.max(id.checked_add(1).ok_or_else(invalid)?);
            match kind {
                "batch" => {
                    pending.insert(id);
                }
                "bad" => quarantined += 1,
                _ => return Err(invalid()),
            }
            let len = entry.metadata()?.len();
            if pending.len() + quarantined > MAX_FILES || len > MAX_PACKET {
                return Err(invalid());
            }
            bytes += len;
        }
        if destination.is_empty() || bytes > limit {
            return Err(invalid());
        }
        if metadata.try_exists()? {
            let mut buf = Vec::new();
            File::open(&metadata)?
                .take(destination.len() as u64 + 1)
                .read_to_end(&mut buf)?;
            if buf != destination.as_bytes() {
                return Err(invalid());
            }
        } else {
            if !pending.is_empty() || quarantined > 0 || interrupted {
                return Err(invalid());
            }
            let mut f = file(&metadata)?;
            f.write_all(destination.as_bytes())?;
            f.sync_all()?;
            File::open(dir)?.sync_all()?;
        }
        if interrupted {
            fs::remove_file(dir.join(".pending"))?;
        }
        Ok(Self {
            dir: dir.to_owned(),
            _lock: lock,
            pending,
            next,
            bytes,
            limit,
            quarantined,
        })
    }

    pub fn empty(&self) -> bool {
        self.pending.is_empty()
    }
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    pub fn push(&mut self, records: &[Record]) -> io::Result<()> {
        if self.pending.len() + self.quarantined >= MAX_FILES {
            return Err(Error::from(ErrorKind::StorageFull));
        }
        let id = self.next;
        self.next = id.checked_add(1).ok_or_else(invalid)?;
        let mut packed = serde_json::to_vec(records)?;
        packed.extend_from_slice(&crc32fast::hash(&packed).to_le_bytes());
        let n = packed.len() as u64;
        if n > MAX_PACKET || n + self.bytes > self.limit {
            return Err(Error::from(ErrorKind::StorageFull));
        }
        let temp = self.dir.join(".pending");
        let mut f = file(&temp)?;
        let path = self.dir.join(format!("{id:020}.batch"));
        let res = f
            .write_all(&packed)
            .and_then(|_| f.sync_all())
            .and_then(|_| fs::rename(&temp, path));
        if let Err(e) = res {
            let _ = fs::remove_file(temp);
            return Err(e);
        }
        self.bytes += n;
        self.pending.insert(id);
        File::open(&self.dir)?.sync_all()
    }
    pub fn peek(&mut self) -> io::Result<Option<Vec<Record>>> {
        let Some(&id) = self.pending.first() else {
            return Ok(None);
        };
        let path = self.dir.join(format!("{id:020}.batch"));
        let mut data = Vec::new();
        OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&path)?
            .take(MAX_PACKET + 1)
            .read_to_end(&mut data)?;
        if (4..=MAX_PACKET as usize).contains(&data.len()) {
            let (payload, crc) = data.split_at(data.len() - 4);
            if crc32fast::hash(payload).to_le_bytes() == crc
                && let Ok(records) = serde_json::from_slice::<Vec<Record>>(payload)
            {
                return Ok(Some(records));
            }
        }
        fs::rename(&path, self.dir.join(format!("{id:020}.bad")))?;
        self.pending.remove(&id);
        self.quarantined += 1;
        Err(invalid())
    }
    pub fn pop(&mut self) -> io::Result<()> {
        let &id = self.pending.first().ok_or_else(invalid)?;
        let path = self.dir.join(format!("{id:020}.batch"));
        let n = fs::metadata(&path)?.len();
        fs::remove_file(path)?;
        self.bytes = self.bytes.saturating_sub(n);
        self.pending.remove(&id);
        File::open(&self.dir)?.sync_all()
    }
}
