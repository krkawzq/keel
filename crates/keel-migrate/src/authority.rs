//! Durable, planned transfer on a trusted shared filesystem.
//!
//! The caller must serialize its local router barrier, authenticate both peers,
//! validate the offer and sealed image, and keep all writers stopped on error.
//! See docs/operations/master-authority.md for the filesystem contract.

use crate::{Offer, Seal, Transfer, WIRE_VERSION};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

const HEAD: &str = "authority";
// The format identifies the lock protocol as well as the serialized record.
// Different lock families cannot safely serialize a common authority.
const MAGIC: &[u8] = b"KEELAUTH\x02";
const MAX_BYTES: usize = 8 << 20;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid authority identity, offer, or seal")]
    Invalid,
    #[error("authority owner, term, attempt or decision conflict")]
    Conflict,
    #[error("authority deadline expired before publication")]
    Deadline,
    #[error("invalid authority file")]
    Corrupt,
    #[error("authority storage unavailable: {0}")]
    Storage(#[from] io::Error),
    #[error("authority publication uncertain, keep writers fenced and read back: {0}")]
    Uncertain(#[source] io::Error),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Record {
    pub cluster: u128,
    pub owner_epoch: u64,
    pub term: u64,
    pub phase: Phase,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Phase {
    Initial,
    Pending(Proof),
    Prepared(Proof),
    Aborted(Proof),
    Committed(Proof),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Proof {
    pub transfer: Transfer,
    pub family: String,
    pub version: u32,
    pub offer_digest: [u8; 32],
    pub seal: Option<Seal>,
}

impl Proof {
    fn new(transfer: Transfer, offer: &Offer<impl Serialize>) -> Result<Self, Error> {
        if offer.wire != WIRE_VERSION
            || offer.family.is_empty()
            || offer.version == 0
            || transfer.cluster == 0
            || transfer.attempt == 0
            || transfer.source_epoch == 0
            || transfer.target_epoch == 0
            || transfer.source_epoch == transfer.target_epoch
            || transfer.term == 0
            || transfer.term == u64::MAX
        {
            return Err(Error::Invalid);
        }
        let bytes = postcard::to_stdvec(offer).map_err(|_| Error::Invalid)?;
        Ok(Self {
            transfer,
            family: offer.family.clone(),
            version: offer.version,
            offer_digest: Sha256::digest(bytes).into(),
            seal: None,
        })
    }

    fn sealed(mut self, seal: &Seal) -> Result<Self, Error> {
        let mut lanes = BTreeSet::new();
        if seal.through < self.transfer.base
            || seal
                .lanes
                .iter()
                .any(|l| !lanes.insert((l.participant, l.lane)))
        {
            return Err(Error::Invalid);
        }
        self.seal = Some(seal.clone());
        Ok(self)
    }
}

/// One pre-existing, private directory per cluster. Cloning a handle carries
/// no writer rights. Every operation opens and locks the same stable inode.
#[derive(Clone, Debug)]
pub struct Authority {
    dir: PathBuf,
    deadline: Option<Instant>,
    cluster: u128,
    #[cfg(test)]
    fail_after_rename: bool,
}

/// Holds the authority lock only for a cross-host exclusion probe.
#[must_use]
pub struct LockProbe {
    _guard: File,
}

impl Authority {
    pub fn new(dir: impl AsRef<Path>, cluster: u128) -> Self {
        Self {
            dir: dir.as_ref().to_owned(),
            deadline: None,
            cluster,
            #[cfg(test)]
            fail_after_rename: false,
        }
    }

    /// Bound lock contention and reject late publication on this handle.
    /// A filesystem call already in progress cannot be interrupted here.
    pub fn until(&self, deadline: Instant) -> Self {
        Self {
            deadline: Some(deadline.min(self.deadline.unwrap_or(deadline))),
            ..self.clone()
        }
    }

    fn check_time(&self) -> Result<(), Error> {
        if self.deadline.is_some_and(|d| Instant::now() >= d) {
            return Err(Error::Deadline);
        }
        Ok(())
    }

    fn acquire(&self, file: &File) -> Result<(), Error> {
        loop {
            self.check_time()?;
            match keel_file_lock::try_exclusive(file) {
                Ok(true) => return Ok(()),
                Ok(false) => std::thread::sleep(Duration::from_millis(1)),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            }
        }
    }

    fn open_lock(&self) -> Result<File, Error> {
        self.check_time()?;
        let lock = self.dir.join("lock");
        regular(&lock)?;
        Ok(OpenOptions::new().read(true).write(true).open(lock)?)
    }

    /// A holds this guard while B tries the same inode. A successful second
    /// acquisition indicates separate directories or host-local locks.
    pub fn try_probe(&self) -> Result<Option<LockProbe>, Error> {
        let file = self.open_lock()?;
        Ok(keel_file_lock::try_exclusive(&file)?.then_some(LockProbe { _guard: file }))
    }

    /// Initialize an empty directory once. A fresh process epoch cannot adopt
    /// an initialized cluster, including after abort or loss of its owner.
    pub fn bootstrap(&self, epoch: u64) -> Result<Record, Error> {
        if self.cluster == 0 || epoch == 0 {
            return Err(Error::Invalid);
        }
        let initial = Record {
            cluster: self.cluster,
            owner_epoch: epoch,
            term: 1,
            phase: Phase::Initial,
        };
        self.check_time()?;
        let path = self.dir.join("lock");
        // Creating a replacement lock in an initialized directory could let
        // a retry trust the old HEAD under a different serialization domain.
        if !path.try_exists()? && fs::read_dir(&self.dir)?.next().transpose()?.is_some() {
            return Err(Error::Conflict);
        }
        self.check_time()?;
        match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(file) => {
                self.acquire(&file)?;
                if fs::read_dir(&self.dir)?.any(|entry| !entry.is_ok_and(|e| e.path() == path)) {
                    return Err(Error::Conflict);
                }
                // A missing HEAD in a used directory must never reinitialize it.
                file.sync_all()?;
                File::open(&self.dir)?.sync_all()?;
                self.publish(&initial)?;
                Ok(initial)
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                let current = self.read()?;
                if initial != current {
                    return Err(Error::Conflict);
                }
                Ok(current)
            }
            Err(e) => Err(e.into()),
        }
    }

    /// Read a durable decision under the same lock as writers. A Pending or
    /// Prepared record alone cannot release a source that has stopped.
    pub fn read(&self) -> Result<Record, Error> {
        let (_lock, current) = self.lock_current()?;
        Ok(current)
    }

    /// Persist the authenticated attempt before installing participant holds.
    pub fn begin(
        &self,
        transfer: Transfer,
        offer: &Offer<impl Serialize>,
    ) -> Result<Record, Error> {
        let proof = Proof::new(transfer, offer)?;
        self.update(|current| {
            if transfer.cluster != current.cluster
                || transfer.source_epoch != current.owner_epoch
                || transfer.term != current.term
            {
                return Err(Error::Conflict);
            }
            match &current.phase {
                Phase::Pending(p) if *p == proof => return Ok(()),
                Phase::Pending(_) | Phase::Prepared(_) => return Err(Error::Conflict),
                Phase::Committed(p) | Phase::Aborted(p) => {
                    if transfer.attempt == p.transfer.attempt {
                        return Err(Error::Conflict);
                    }
                    self.archive(current, p.transfer.attempt)?;
                }
                Phase::Initial => {}
            }
            if self.history(transfer.attempt).try_exists()? {
                return Err(Error::Conflict);
            }
            current.phase = Phase::Pending(proof);
            Ok(())
        })
    }

    /// Record the verified cut while both writers are frozen.
    pub fn prepare(&self, transfer: Transfer, seal: &Seal) -> Result<Record, Error> {
        self.update(|current| match &current.phase {
            Phase::Pending(p) if p.transfer == transfer => {
                current.phase = Phase::Prepared(p.clone().sealed(seal)?);
                Ok(())
            }
            Phase::Prepared(p) if p.transfer == transfer && p.seal.as_ref() == Some(seal) => Ok(()),
            _ => Err(Error::Conflict),
        })
    }

    /// Irrevocably replace the owner. Never interpret an error as an abort.
    pub fn commit(&self, transfer: Transfer, seal: &Seal) -> Result<Record, Error> {
        self.update(|current| match &current.phase {
            Phase::Prepared(p) | Phase::Committed(p)
                if p.transfer == transfer && p.seal.as_ref() == Some(seal) =>
            {
                current.owner_epoch = transfer.target_epoch;
                current.term = transfer.term.checked_add(1).ok_or(Error::Invalid)?;
                current.phase = Phase::Committed(p.clone());
                Ok(())
            }
            _ => Err(Error::Conflict),
        })
    }

    /// Check the target's exact local evidence against the current grant
    /// before activation, including when a commit reply was lost.
    pub fn verify_commit(
        &self,
        transfer: Transfer,
        offer: &Offer<impl Serialize>,
        seal: &Seal,
    ) -> Result<Record, Error> {
        let proof = Proof::new(transfer, offer)?.sealed(seal)?;
        let current = self.read()?;
        if current.owner_epoch != transfer.target_epoch
            || current.term != transfer.term + 1
            || current.phase != Phase::Committed(proof)
        {
            return Err(Error::Conflict);
        }
        Ok(current)
    }

    /// Persist rollback before reconciling participants and reopening A.
    pub fn abort(&self, transfer: Transfer) -> Result<Record, Error> {
        self.update(|current| match &current.phase {
            Phase::Pending(p) | Phase::Prepared(p) | Phase::Aborted(p)
                if p.transfer == transfer =>
            {
                current.phase = Phase::Aborted(p.clone());
                Ok(())
            }
            _ => Err(Error::Conflict),
        })
    }

    fn lock_current(&self) -> Result<(File, Record), Error> {
        let file = self.open_lock()?;
        self.acquire(&file)?;
        self.check_time()?;
        let current = load(&self.dir.join(HEAD))?;
        if current.cluster != self.cluster {
            return Err(Error::Conflict);
        }
        // The previous process may have crashed between rename and fsync.
        File::open(&self.dir)?
            .sync_all()
            .map_err(Error::Uncertain)?;
        self.check_time()?;
        Ok((file, current))
    }

    fn update(
        &self,
        change: impl FnOnce(&mut Record) -> Result<(), Error>,
    ) -> Result<Record, Error> {
        let (_lock, old) = self.lock_current()?;
        let mut next = old.clone();
        change(&mut next)?;
        if next != old {
            self.publish(&next)?;
        }
        Ok(next)
    }

    fn history(&self, attempt: u128) -> PathBuf {
        self.dir.join(format!("decision-{attempt:032x}"))
    }

    // Preserve each terminal decision before replacing it with a new intent.
    // The immutable link also rejects late attempts after intervening aborts.
    fn archive(&self, current: &Record, attempt: u128) -> Result<(), Error> {
        let history = self.history(attempt);
        match fs::hard_link(self.dir.join(HEAD), &history) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                if load(&history)? != *current {
                    return Err(Error::Conflict);
                }
            }
            Err(e) => return Err(e.into()),
        }
        File::open(&self.dir)?.sync_all()?;
        Ok(())
    }

    fn publish(&self, record: &Record) -> Result<(), Error> {
        self.check_time()?;
        let body = postcard::to_stdvec(record).map_err(|_| Error::Invalid)?;
        if body.len() > MAX_BYTES {
            return Err(Error::Invalid);
        }
        let dir = File::open(&self.dir)?;
        let tmp = self.dir.join("next");
        // Discard only unpublished scratch from a prior interrupted write.
        match fs::remove_file(&tmp) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
        let mut file = File::create_new(&tmp)?;
        file.write_all(MAGIC)?;
        file.write_all(&Sha256::digest(&body))?;
        file.write_all(&body)?;
        file.sync_all()?;
        self.check_time()?;
        fs::rename(tmp, self.dir.join(HEAD)).map_err(Error::Uncertain)?;
        #[cfg(test)]
        if self.fail_after_rename {
            return Err(Error::Uncertain(io::Error::other(
                "injected directory sync failure",
            )));
        }
        dir.sync_all().map_err(Error::Uncertain)
    }
}

// Opening a FIFO can wait indefinitely before any read deadline is checked.
// The authority directory is private and its inode names must remain stable.
fn regular(path: &Path) -> Result<(), Error> {
    if !fs::symlink_metadata(path)?.is_file() {
        return Err(Error::Corrupt);
    }
    Ok(())
}

fn load(path: &Path) -> Result<Record, Error> {
    regular(path)?;
    let mut file = File::open(path)?;
    let mut magic = [0; MAGIC.len()];
    let mut digest = [0; 32];
    file.read_exact(&mut magic)?;
    file.read_exact(&mut digest)?;
    let mut body = Vec::new();
    file.take((MAX_BYTES + 1) as u64).read_to_end(&mut body)?;
    if magic != MAGIC || body.len() > MAX_BYTES || digest != <[u8; 32]>::from(Sha256::digest(&body))
    {
        return Err(Error::Corrupt);
    }
    let (record, rest) = postcard::take_from_bytes(&body).map_err(|_| Error::Corrupt)?;
    if !rest.is_empty() {
        return Err(Error::Corrupt);
    }
    Ok(record)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LaneCut, Mode, Section};
    use std::{
        env,
        sync::{
            Barrier,
            atomic::{AtomicU64, Ordering},
        },
        thread,
    };

    struct Fixture(Authority);

    impl Fixture {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let dir = env::var_os("KEEL_TEST_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(env::temp_dir)
                .join(format!(
                    "keel-authority-{}-{}",
                    std::process::id(),
                    NEXT.fetch_add(1, Ordering::Relaxed)
                ));
            fs::create_dir(&dir).unwrap();
            let store = Authority::new(dir, transfer().cluster);
            store.bootstrap(transfer().source_epoch).unwrap();
            Self(store)
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0.dir).unwrap();
        }
    }

    fn transfer() -> Transfer {
        Transfer {
            cluster: 7,
            attempt: 11,
            source_epoch: 44,
            target_epoch: 12,
            term: 1,
            base: 10,
        }
    }

    fn offer() -> Offer<Vec<u8>> {
        Offer {
            wire: WIRE_VERSION,
            family: "test".into(),
            version: 1,
            sections: vec![Section {
                id: 1,
                name: "a".into(),
                mode: Mode::Live,
                requires: vec![],
            }],
            binding: vec![1, 2, 3],
        }
    }

    fn seal() -> Seal {
        Seal {
            through: 12,
            state_root: [8; 32],
            lanes: vec![LaneCut {
                participant: 1,
                incarnation: 2,
                lane: 1,
                accepted_command: 33,
                applied_report: 45,
            }],
        }
    }

    #[test]
    fn independent_opens_cannot_acquire_or_release_a_live_probe() {
        let a = &Fixture::new().0;
        let guard = a.try_probe().unwrap().unwrap();
        for _ in 0..32 {
            drop(a.open_lock().unwrap());
            assert!(a.try_probe().unwrap().is_none());
        }
        drop(guard);
        assert!(a.try_probe().unwrap().is_some());
    }

    #[test]
    fn contended_commit_deadline_does_not_release_the_source() {
        let a = &Fixture::new().0;
        let t = transfer();
        let s = seal();
        a.begin(t, &offer()).unwrap();
        a.prepare(t, &s).unwrap();
        let lock = a.open_lock().unwrap();
        a.acquire(&lock).unwrap();
        let until = Instant::now() + Duration::from_millis(20);
        assert!(matches!(a.until(until).commit(t, &s), Err(Error::Deadline)));
        drop(lock);
        assert_eq!(a.abort(t).unwrap().owner_epoch, t.source_epoch);
    }

    #[test]
    fn expired_bootstrap_leaves_a_fresh_directory_available() {
        let a = &Fixture::new().0;
        let path = a.dir.join("fresh");
        fs::create_dir(&path).unwrap();
        let fresh = Authority::new(&path, a.cluster);
        let epoch = transfer().source_epoch;
        assert!(matches!(
            fresh.until(Instant::now()).bootstrap(epoch),
            Err(Error::Deadline)
        ));
        assert!(fs::read_dir(&path).unwrap().next().is_none());
        assert_eq!(fresh.bootstrap(epoch).unwrap().owner_epoch, epoch);
    }

    #[test]
    fn bootstrap_refuses_to_recreate_a_missing_lock_in_a_used_directory() {
        let a = &Fixture::new().0;
        let lock = a.dir.join("lock");
        fs::remove_file(&lock).unwrap();
        for _ in 0..2 {
            assert!(a.bootstrap(transfer().source_epoch).is_err());
            assert!(!lock.exists());
        }
    }

    #[test]
    fn timed_out_abort_can_be_retried_without_overriding_a_commit() {
        for committed in [false, true] {
            let a = &Fixture::new().0;
            let t = transfer();
            a.begin(t, &offer()).unwrap();
            let prepared = a.prepare(t, &seal()).unwrap();
            let lock = a.open_lock().unwrap();
            a.acquire(&lock).unwrap();
            thread::scope(|scope| {
                let mut waiters = Vec::new();
                for _ in 0..32 {
                    waiters.push(scope.spawn(|| {
                        let deadline = Instant::now() + Duration::from_millis(10);
                        let bound = a.until(deadline).until(deadline + Duration::from_secs(30));
                        assert!(matches!(bound.abort(t), Err(Error::Deadline)));
                    }));
                }
                for waiter in waiters {
                    waiter.join().unwrap();
                }
            });
            drop(lock);
            assert_eq!(a.read().unwrap(), prepared);
            if committed {
                let grant = a.commit(t, &seal()).unwrap();
                assert!(matches!(a.abort(t), Err(Error::Conflict)));
                assert_eq!(a.read().unwrap(), grant);
            } else {
                let retry = a
                    .until(Instant::now() + Duration::from_secs(5))
                    .abort(t)
                    .unwrap();
                assert_eq!(retry.owner_epoch, t.source_epoch);
                assert_eq!(a.abort(t).unwrap(), retry);
            }
        }
    }

    #[test]
    fn exact_evidence_and_restart_fence() {
        let a = &Fixture::new().0;
        let t = transfer();
        let s = seal();
        let b = Authority::new(&a.dir, t.cluster);
        assert_eq!(a.bootstrap(t.source_epoch).unwrap().term, 1);
        assert!(b.bootstrap(t.target_epoch).is_err());
        assert!(Authority::new(&a.dir, t.cluster + 1).read().is_err());
        for stale in [
            Transfer { term: 2, ..t },
            Transfer { cluster: 8, ..t },
            Transfer {
                source_epoch: 9,
                ..t
            },
            Transfer {
                target_epoch: t.source_epoch,
                ..t
            },
            Transfer {
                term: u64::MAX,
                ..t
            },
        ] {
            assert!(a.begin(stale, &offer()).is_err());
        }
        let pending = a.begin(t, &offer()).unwrap();
        assert_eq!(a.begin(t, &offer()).unwrap(), pending);
        let mut other = offer();
        other.binding.push(0);
        assert!(b.begin(t, &other).is_err());
        assert!(a.commit(t, &s).is_err());
        let mut bad = s.clone();
        bad.lanes.push(s.lanes[0].clone());
        assert!(a.prepare(t, &bad).is_err());
        assert!(
            a.prepare(
                t,
                &Seal {
                    through: t.base - 1,
                    ..s.clone()
                }
            )
            .is_err()
        );
        assert_eq!(a.prepare(t, &s).unwrap(), b.prepare(t, &s).unwrap());
        assert!(b.verify_commit(t, &offer(), &s).is_err());
        let mut changed = s.clone();
        changed.lanes[0].accepted_command += 1;
        assert!(a.commit(t, &changed).is_err());
        let grant = a.commit(t, &s).unwrap();
        assert_eq!((grant.owner_epoch, grant.term), (t.target_epoch, 2));
        assert_eq!(grant, b.verify_commit(t, &offer(), &s).unwrap());
        assert!(b.verify_commit(t, &offer(), &changed).is_err());
        assert!(b.verify_commit(t, &other, &s).is_err());
        assert!(b.bootstrap(t.source_epoch).is_err());
        assert!(b.bootstrap(t.target_epoch).is_err());
        assert!(a.abort(t).is_err());
        let next = Transfer {
            term: 2,
            source_epoch: t.target_epoch,
            target_epoch: t.source_epoch,
            attempt: 33,
            ..t
        };
        b.begin(next, &offer()).unwrap();
        assert!(a.commit(t, &s).is_err());
        b.prepare(next, &s).unwrap();
        assert_eq!(b.commit(next, &s).unwrap().term, 3);
    }

    #[test]
    fn abort_does_not_recycle_an_attempt_or_advance_term() {
        let a = &Fixture::new().0;
        let t = transfer();
        a.begin(t, &offer()).unwrap();
        let aborted = a.abort(t).unwrap();
        assert_eq!(a.abort(t).unwrap(), aborted);
        assert_eq!(
            (aborted.owner_epoch, aborted.term),
            (t.source_epoch, t.term)
        );
        let next = Transfer {
            attempt: t.attempt + 1,
            ..t
        };
        a.begin(next, &offer()).unwrap();
        assert!(a.abort(t).is_err());
        a.prepare(next, &seal()).unwrap();
        a.abort(next).unwrap();
        assert!(a.commit(next, &seal()).is_err());
        assert!(a.begin(t, &offer()).is_err());
        assert!(
            a.begin(
                Transfer {
                    target_epoch: 123,
                    ..t
                },
                &offer()
            )
            .is_err()
        );
        a.begin(Transfer { attempt: 90, ..t }, &offer()).unwrap();
        assert_eq!(load(&a.history(t.attempt)).unwrap(), aborted);
    }

    #[test]
    fn commit_and_abort_have_only_one_winner() {
        let a = &Fixture::new().0;
        let t = transfer();
        a.begin(t, &offer()).unwrap();
        a.prepare(t, &seal()).unwrap();
        let gate = Barrier::new(2);
        let (commit, abort) = thread::scope(|s| {
            let join = s.spawn(|| {
                gate.wait();
                a.commit(t, &seal())
            });
            gate.wait();
            let abort = a.abort(t);
            (join.join().unwrap(), abort)
        });
        match (commit, abort) {
            (Ok(r), Err(Error::Conflict)) | (Err(Error::Conflict), Ok(r)) => {
                assert_eq!(a.read().unwrap(), r)
            }
            other => panic!("expected one durable decision, got {other:?}"),
        }
    }

    #[test]
    fn publication_uncertainty_requires_reconciliation() {
        let a = &Fixture::new().0;
        let t = transfer();
        a.begin(t, &offer()).unwrap();
        let prepared = a.prepare(t, &seal()).unwrap();
        fs::write(a.dir.join("next"), b"partial data").unwrap();
        assert_eq!(a.read().unwrap(), prepared);
        let mut writer = a.clone();
        writer.fail_after_rename = true;
        assert!(matches!(
            writer.commit(t, &seal()),
            Err(Error::Uncertain(_))
        ));
        let restarted = Authority::new(&a.dir, t.cluster);
        assert!(restarted.abort(t).is_err());
        let committed = restarted.verify_commit(t, &offer(), &seal()).unwrap();
        assert_eq!(restarted.commit(t, &seal()).unwrap(), committed);
        assert_eq!(committed.term, 2);
    }

    #[cfg(unix)]
    #[test]
    fn reject_indirect_decisions_and_replaced_lock_files() {
        for name in [HEAD, "lock"] {
            let a = &Fixture::new().0;
            let old = a.dir.join("original");
            let path = a.dir.join(name);
            fs::rename(&path, &old).unwrap();
            std::os::unix::fs::symlink(&old, &path).unwrap();
            assert!(matches!(a.read(), Err(Error::Corrupt)));
        }
    }

    #[test]
    fn corrupt_or_missing_state_never_rebootstraps() {
        let a = &Fixture::new().0;
        let path = a.dir.join(HEAD);
        let mut bytes = fs::read(&path).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        fs::write(&path, &bytes).unwrap();
        assert!(matches!(a.read(), Err(Error::Corrupt)));
        assert!(a.begin(transfer(), &offer()).is_err());
        fs::remove_file(&path).unwrap();
        assert!(a.bootstrap(transfer().source_epoch).is_err());
        assert!(a.read().is_err());
    }
}
