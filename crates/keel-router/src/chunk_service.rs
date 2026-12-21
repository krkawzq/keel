//! Authority for discoverable copies. RPC replies acknowledge a worker's journal
//! independently of the directory cursor carried by that same worker.
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::hash::{BuildHasher, RandomState};
use std::time::{Duration, Instant};

use crate::chunk_dir::ChunkDirectory;
use crate::chunk_wire::*;
use crate::wire::ChunkPeerWire;
use keel_link::{Addr, Endpoint, EpId, Incarnation, Link, Peer, Request, SessionId};

const BATCH: usize = 2048;
const MAX_PAGE: usize = 1 << 20;
const MAX_LOG: usize = 128 << 20;
const MAX_RETIRED: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
struct Binding {
    addr: Addr,
    session: Option<(SessionId, Incarnation)>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct Worker<T = Instant> {
    binding: Binding,
    info: ChunkWorkerInfo,
    ack: u64,
    applied: u64,
    stats: ChunkCounters,
    last: T,
    inventory_start: Option<(u64, u64)>,
    sweep_before: Option<u64>,
    inventory_epoch: Option<u64>,
    rescan: bool,
    drain_epoch: u64,
    ready: bool,
    cursor: Option<(u64, ChunkKey)>,
    moved: u64,
    transfers: VecDeque<(u64, ChunkKey, ChunkLocation)>,
    timed_out: bool,
}

impl Worker {
    fn advertised(&self) -> ChunkWorkerInfo {
        let mut info = self.info.clone();
        if info.mode != ChunkMode::Active || self.inventory_epoch.is_none() {
            info.capacity.accepting_spill = false;
            info.capacity.free_bytes = 0;
        }
        info.peer.free_bytes = info.capacity.free_bytes;
        info
    }
}

fn peer_bytes(p: &ChunkPeerWire) -> usize {
    // Reserve space for identifiers, counters, length prefixes and codec overhead.
    512 + p.proc_name.len()
        + p.ep_name.len()
        + p.link_addr.as_ref().map_or(0, String::len)
        + p.fabric_addr.len()
        + 2 * p.arena_desc.len()
}

#[derive(Default)]
struct Journal {
    revision: u64,
    changes: VecDeque<Box<ChunkChange>>,
    bytes: usize,
    dirty: bool,
}
impl Journal {
    fn cost(c: &ChunkChange) -> usize {
        match c {
            ChunkChange::Peer(w) => peer_bytes(&w.peer),
            _ => std::mem::size_of::<ChunkChange>() + 32,
        }
    }
    fn append(&mut self, c: ChunkChange) {
        self.bytes += Self::cost(&c);
        self.revision += 1;
        self.changes.push_back(Box::new(c));
        self.dirty = true;
        while self.bytes > MAX_LOG {
            self.bytes -= Self::cost(&self.changes.pop_front().unwrap());
        }
    }
    fn offset(&self, base: u64) -> Option<usize> {
        let lag = usize::try_from(self.revision.checked_sub(base)?).ok()?;
        self.changes.len().checked_sub(lag)
    }
    fn fill(&self, out: &mut ChunkSyncReply) {
        let Some(offset) = self.offset(out.from_revision) else {
            out.action = SyncAction::Resnapshot;
            return;
        };
        let mut bytes = 16384; // leave space for the reply header and migration hints
        out.to_revision = out.from_revision;
        for change in self.changes.range(offset..).take(BATCH) {
            bytes += Self::cost(change);
            if bytes > MAX_PAGE {
                break;
            }
            out.changes.push((**change).clone());
            out.to_revision += 1;
        }
        out.has_more = out.to_revision < self.revision;
    }
}

pub(crate) struct ChunkService {
    pub(crate) directory: ChunkDirectory,
    epoch: u64,
    next_id: u64,
    journal: Journal,
    workers: BTreeMap<String, Worker>,
    retired: HashSet<(Binding, u64)>,
    rejected: u64,
    collect: bool,
    expiry_scan: Instant,
}

impl Default for ChunkService {
    fn default() -> Self {
        let epoch = RandomState::new()
            .hash_one((std::process::id(), Instant::now()))
            .max(1);
        Self {
            directory: ChunkDirectory::default(),
            epoch,
            next_id: 1,
            journal: Journal::default(),
            workers: BTreeMap::new(),
            retired: HashSet::new(),
            rejected: 0,
            collect: false,
            expiry_scan: Instant::now(),
        }
    }
}

impl ChunkService {
    pub(crate) fn pending(&self) -> bool {
        self.collect
    }

    /// Workers in planned evacuation remain readable until the handoff is confirmed.
    pub(crate) fn next_expiry_scan(&self) -> Option<Instant> {
        self.workers
            .values()
            .any(|worker| worker.info.mode != ChunkMode::Draining)
            .then(|| self.expiry_scan + Duration::from_secs(1))
    }

    fn lookup(&self, binding: Binding, id: WorkerIdentity) -> Option<String> {
        self.workers
            .iter()
            .find(|(_, w)| w.binding == binding && w.info.identity == id)
            .map(|(n, _)| n.clone())
    }

    pub(crate) fn contains(&self, name: &str) -> bool {
        self.workers.contains_key(name)
    }

    pub(crate) fn detach(&mut self, name: &str) {
        if let Some(w) = self.workers.remove(name) {
            self.retired
                .insert((w.binding, w.info.identity.arena_epoch));
            self.directory
                .detach(w.info.identity, w.info.peer.capacity_bytes);
            self.collect = true;
            self.journal
                .append(ChunkChange::RemovePeer(w.info.identity));
        }
    }

    pub(crate) fn disconnect(&mut self, peer: Peer, session: SessionId) {
        let matches =
            |b: Binding| b.addr.peer == peer && b.session.is_some_and(|(id, _)| id == session);
        let dead: Vec<_> = self
            .workers
            .iter()
            .filter(|(_, w)| matches(w.binding))
            .map(|(n, _)| n.clone())
            .collect();
        for n in dead {
            self.detach(&n);
        }
        self.retired.retain(|(b, _)| !matches(*b));
    }

    pub(crate) fn mode(&mut self, name: &str, mode: ChunkMode) {
        let Some(w) = self.workers.get_mut(name) else {
            return;
        };
        if w.info.mode == mode {
            return;
        }
        w.info.mode = mode;
        w.drain_epoch += 1;
        w.ready = false;
        w.moved = 0;
        w.transfers.clear();
        w.timed_out = false;
        w.cursor = None;
        self.journal.append(ChunkChange::Peer(w.advertised()));
    }
    pub(crate) fn mark_timeout(&mut self, name: &str) {
        if let Some(w) = self.workers.get_mut(name) {
            w.timed_out = true;
        }
    }

    pub(crate) fn drained(&self, name: &str) -> bool {
        self.workers.get(name).is_some_and(|w| {
            w.info.mode == ChunkMode::Draining
                && w.ready
                && w.transfers.is_empty()
                && w.inventory_epoch == Some(w.drain_epoch)
                && w.sweep_before.is_none()
                && self.directory.held(w.info.identity) == 0
        })
    }

    fn register(
        &mut self,
        binding: Binding,
        req: ChunkRegisterReq,
        mode: ChunkMode,
    ) -> ChunkRegisterReply {
        let p = req.peer;
        let mut out = ChunkRegisterReply {
            action: SyncAction::Fenced,
            ..Default::default()
        };
        let name = p.proc_name.clone();
        if name.is_empty()
            || EpId::of(&p.ep_name) != binding.addr.ep
            || p.capacity_bytes == 0
            || req.arena_epoch == 0
            || self.retired.contains(&(binding, req.arena_epoch))
        {
            self.rejected += 1;
            return out;
        }
        if let Some(w) = self.workers.get(&name) {
            if w.binding == binding && w.info.identity.arena_epoch == req.arena_epoch {
                if p.arena_desc == w.info.peer.arena_desc
                    && p.fabric_addr == w.info.peer.fabric_addr
                    && p.capacity_bytes == w.info.peer.capacity_bytes
                {
                    return ChunkRegisterReply {
                        identity: w.info.identity,
                        ack_report_seq: w.ack,
                        mode: w.info.mode,
                        drain_epoch: w.drain_epoch,
                        action: SyncAction::Continue,
                    };
                }
                self.rejected += 1;
                return out;
            }
            if w.binding.addr.peer != binding.addr.peer || w.info.mode == ChunkMode::Draining {
                self.rejected += 1;
                return out;
            }
        }
        // The entire peer roster is part of the first page. Bound it separately
        // so that even a large arena descriptor cannot starve entry pagination.
        let mut bytes = peer_bytes(&p);
        let mut budget = p.capacity_bytes;
        for (n, w) in &self.workers {
            if n != &name {
                bytes += peer_bytes(&w.info.peer);
                let Some(sum) = budget.checked_add(w.info.peer.capacity_bytes) else {
                    return out;
                };
                budget = sum;
            }
        }
        if bytes > MAX_PAGE / 2 || self.retired.len() >= MAX_RETIRED {
            self.rejected += 1;
            return out;
        }
        self.detach(&name);
        let id = WorkerIdentity {
            router_epoch: self.epoch,
            worker_id: self.next_id,
            arena_epoch: req.arena_epoch,
        };
        self.next_id += 1;
        self.directory.register(id, p.capacity_bytes);
        let w = Worker {
            binding,
            info: ChunkWorkerInfo {
                identity: id,
                peer: p,
                mode,
                capacity: Default::default(),
            },
            ack: 0,
            applied: 0,
            stats: Default::default(),
            last: Instant::now(),
            inventory_start: None,
            sweep_before: None,
            inventory_epoch: None,
            rescan: false,
            drain_epoch: 1,
            ready: false,
            cursor: None,
            moved: 0,
            transfers: VecDeque::new(),
            timed_out: false,
        };
        self.journal.append(ChunkChange::Peer(w.advertised()));
        self.workers.insert(name, w);
        out.action = SyncAction::Continue;
        out.identity = id;
        out.mode = mode;
        out.drain_epoch = 1;
        out
    }

    fn snapshot(&mut self, binding: Binding, req: ChunkSnapshotReq) -> ChunkSnapshotReply {
        let Some(name) = self.lookup(binding, req.identity) else {
            self.rejected += 1;
            return ChunkSnapshotReply {
                action: SyncAction::ReRegister,
                ..Default::default()
            };
        };
        self.workers.get_mut(&name).unwrap().last = Instant::now();
        let base = req.base_revision.unwrap_or(self.journal.revision);
        if self.journal.offset(base).is_none() || req.after.is_some() != req.base_revision.is_some()
        {
            return ChunkSnapshotReply {
                action: SyncAction::Resnapshot,
                ..Default::default()
            };
        }
        let peers = if req.after.is_none() {
            self.workers.values().map(Worker::advertised).collect()
        } else {
            vec![]
        };
        let (entries, next) = self.directory.page(req.after, BATCH);
        ChunkSnapshotReply {
            action: SyncAction::Continue,
            base_revision: base,
            peers,
            entries,
            next,
        }
    }

    fn invalidate(&mut self, key: ChunkKey, expected: ChunkLocation) {
        if self.directory.location(&key) == Some(expected) {
            self.directory.remove(key);
            self.journal.append(ChunkChange::Remove(key, expected));
        }
    }

    fn mutate(&mut self, name: &str, seq: u64, mutation: ChunkMutation, sweep: &mut usize) {
        let worker = &self.workers[name];
        let id = worker.info.identity;
        let budget = worker.info.peer.capacity_bytes;
        let inventory = worker
            .inventory_start
            .map(|(start, _)| start)
            .or(worker.sweep_before);
        match mutation {
            ChunkMutation::Evict { key, generation } => {
                if let Some(loc) = self.directory.location(&key)
                    && loc.worker == id
                    && loc.generation == generation
                {
                    self.invalidate(key, loc);
                }
            }
            ChunkMutation::Publish {
                key,
                generation,
                offset,
                len,
                expected,
                source_drain_epoch,
            } => {
                if generation == 0
                    || len == 0
                    || offset
                        .checked_add(u64::from(len))
                        .is_none_or(|end| end > budget)
                {
                    self.rejected += 1;
                    return;
                }
                let loc = ChunkLocation {
                    worker: id,
                    generation,
                    offset,
                    len,
                };
                let old = self.directory.location(&key);
                let mut source = None;
                if let Some(previous) = expected {
                    if old != Some(previous)
                        || worker.info.mode != ChunkMode::Active
                        || id == previous.worker
                    {
                        self.rejected += 1;
                        return;
                    }
                    source = self.workers.values_mut().find(|s| {
                        s.info.identity == previous.worker
                            && s.info.mode == ChunkMode::Draining
                            && s.drain_epoch == source_drain_epoch
                    });
                    if source.is_none() {
                        self.rejected += 1;
                        return;
                    }
                } else if let Some(prev) = old {
                    // A secondary copy must never displace a live primary.
                    if prev.worker != id
                        || prev.generation > generation
                        || (prev.generation == generation && prev != loc)
                    {
                        return;
                    }
                }
                // A new inventory can replace every slot of a full arena. Entries
                // older than this scan must not consume the new inventory's quota.
                while !self.directory.insert(key, loc, seq, budget) {
                    let Some(prev_key) =
                        inventory.and_then(|before| self.directory.omitted(id, before))
                    else {
                        self.rejected += 1;
                        return;
                    };
                    if *sweep == 0 {
                        self.workers.get_mut(name).unwrap().rescan = true;
                        return;
                    }
                    *sweep -= 1;
                    let prev = self.directory.remove(prev_key).unwrap();
                    self.journal.append(ChunkChange::Remove(prev_key, prev));
                }
                if old != Some(loc) {
                    if let Some(source) = source {
                        source.transfers.push_back((
                            self.journal.revision + 1,
                            key,
                            expected.unwrap(),
                        ));
                    }
                    self.journal.append(ChunkChange::Upsert(key, loc));
                }
            }
        }
    }

    fn sync(&mut self, binding: Binding, req: ChunkSyncRequest) -> ChunkSyncReply {
        let mut out = ChunkSyncReply {
            router_epoch: self.epoch,
            from_revision: req.applied_revision,
            ..Default::default()
        };
        let id = req.identity;
        let Some(name) = self.lookup(binding, id) else {
            self.rejected += 1;
            out.action = SyncAction::ReRegister;
            return out;
        };
        let worker = self.workers.get_mut(&name).unwrap();
        worker.last = Instant::now();
        out.mode = worker.info.mode;
        out.drain_epoch = worker.drain_epoch;
        out.ack_report_seq = worker.ack;
        let seq = req.report_seq;
        if seq == 0
            || seq > worker.ack.saturating_add(1)
            || req.mutations.len() + req.touches.len() + req.stale.len() > BATCH
        {
            self.rejected += 1;
            out.action = SyncAction::ReRegister;
            return out;
        }
        let mut sweep = BATCH;
        if seq > worker.ack {
            let old = worker.advertised();
            let current = req.drain_epoch == worker.drain_epoch;
            let inventory = match req.inventory {
                Inventory::Begin | Inventory::Complete => {
                    worker.inventory_start = Some((seq, req.drain_epoch));
                    worker.rescan = false;
                    worker.inventory_epoch = None;
                    worker.sweep_before = None;
                    worker.ready = false;
                    true
                }
                Inventory::Continue | Inventory::End => worker.inventory_start.is_some(),
                Inventory::Live => false,
            };
            if !matches!(req.inventory, Inventory::Live) && !inventory {
                out.action = SyncAction::ReRegister;
                return out;
            }
            if matches!(req.inventory, Inventory::End | Inventory::Complete) {
                let (before, epoch) = worker.inventory_start.take().unwrap();
                if (epoch == worker.drain_epoch && current)
                    || worker.info.mode != ChunkMode::Draining
                {
                    worker.sweep_before = Some(before);
                    worker.inventory_epoch = Some(epoch);
                }
            }
            worker.ack = seq;
            worker.applied = req.applied_revision.min(self.journal.revision);
            worker.ready = current
                && req.drain_ready
                && worker.inventory_epoch == Some(worker.drain_epoch)
                && !inventory
                && worker.info.mode == ChunkMode::Draining;
            worker.info.capacity = req.capacity;
            worker.info.capacity.free_bytes = worker
                .info
                .capacity
                .free_bytes
                .min(worker.info.peer.capacity_bytes);
            worker.stats = req.stats;
            let advertised = worker.advertised();
            if old.capacity != advertised.capacity {
                self.journal.append(ChunkChange::Peer(advertised));
            }
            for mutation in req.mutations {
                self.mutate(&name, seq, mutation, &mut sweep);
            }
            for (k, loc) in req.touches {
                self.directory.touch(k, loc);
            }
            for (k, loc) in req.stale {
                // A reader cannot vote a draining source out of its transfer obligation.
                if self
                    .workers
                    .values()
                    .any(|w| w.info.identity == loc.worker && w.info.mode == ChunkMode::Active)
                {
                    self.invalidate(k, loc);
                }
            }
            out.ack_report_seq = seq;
        }
        let worker = self.workers.get_mut(&name).unwrap();
        if worker.rescan {
            worker.ready = false;
            out.action = SyncAction::Resnapshot;
            return out;
        }
        if let Some(before) = worker.sweep_before {
            for _ in 0..sweep {
                let Some(key) = self.directory.omitted(id, before) else {
                    worker.sweep_before = None;
                    break;
                };
                let old = self.directory.remove(key).unwrap();
                self.journal.append(ChunkChange::Remove(key, old));
            }
        }
        // The source keeps its data while the transfer is unacknowledged.
        // If a destination disappears first, re-advertise the frozen source.
        if worker.ready && worker.sweep_before.is_none() {
            for _ in 0..BATCH {
                let Some(&(revision, key, previous)) = worker.transfers.front() else {
                    break;
                };
                if worker.applied < revision {
                    break;
                }
                match self.directory.location(&key) {
                    Some(loc) if loc.worker != id => worker.moved += 1,
                    Some(_) => {}
                    None => {
                        if !self.directory.insert(
                            key,
                            previous,
                            seq,
                            worker.info.peer.capacity_bytes,
                        ) {
                            break;
                        }
                        self.journal.append(ChunkChange::Upsert(key, previous));
                    }
                }
                worker.transfers.pop_front();
            }
            out.migrate = self.directory.candidates(id, &mut worker.cursor);
        }
        self.journal.fill(&mut out);
        out
    }

    fn status(&self) -> AdminChunkStatusReply {
        AdminChunkStatusReply {
            router_epoch: self.epoch,
            revision: self.journal.revision,
            directory_entries: self.directory.len() as u64,
            used_bytes: self.directory.used_bytes(),
            budget_bytes: self.directory.budget_bytes(),
            log_bytes: self.journal.bytes as u64,
            stale_reports_rejected: self.rejected,
            workers: self
                .workers
                .values()
                .map(|w| ChunkWorkerStatus {
                    proc_name: w.info.peer.proc_name.clone(),
                    identity: w.info.identity,
                    mode: w.info.mode,
                    applied_revision: w.applied,
                    revision_lag: self.journal.revision.saturating_sub(w.applied),
                    ack_report_seq: w.ack,
                    capacity_bytes: w.info.peer.capacity_bytes,
                    capacity: w.advertised().capacity,
                    entries: self.directory.held(w.info.identity) as u64,
                    moved: w.moved,
                    drain_ready: w.ready,
                    drain_epoch: w.drain_epoch,
                    drain_timed_out: w.timed_out,
                    stats: w.stats.clone(),
                })
                .collect(),
        }
    }

    pub(crate) fn tick(&mut self, ep: &Endpoint) {
        self.collect = self.directory.collect(BATCH);
        if self.expiry_scan.elapsed() >= Duration::from_secs(1) {
            self.expiry_scan = Instant::now();
            let expired: Vec<_> = self
                .workers
                .iter()
                .filter(|(_, w)| {
                    w.info.mode != ChunkMode::Draining && w.last.elapsed() > Duration::from_secs(30)
                })
                .map(|(name, _)| name.clone())
                .collect();
            for name in expired {
                let w = &self.workers[&name];
                let key = (w.binding, w.info.identity.arena_epoch);
                self.detach(&name);
                // A live process may need to re-register this exact arena.
                self.retired.remove(&key);
            }
        }
        if std::mem::take(&mut self.journal.dirty) {
            for w in self.workers.values() {
                let msg = ChunkNotify {
                    router_epoch: self.epoch,
                    revision: self.journal.revision,
                };
                let _ = ep.send(w.binding.addr, &CHUNK_NOTIFY, msg, Default::default());
            }
        }
    }

    pub(crate) fn handles(method: keel_link::MethodId) -> bool {
        [
            CHUNK_REGISTER.id(),
            CHUNK_SYNC.id(),
            CHUNK_UNREGISTER.id(),
            CHUNK_SNAPSHOT.id(),
            ADMIN_CHUNK_STATUS.id(),
        ]
        .contains(&method)
    }

    pub(crate) fn handle(
        &mut self,
        link: &Link,
        req: Request,
        cluster: &crate::cluster::ClusterState,
    ) {
        let method = req.method();
        let addr = req.from();
        let session = req.source_session();
        if addr.peer != Peer::LOCAL && (session.is_none() || session != link.session(addr.peer)) {
            self.rejected += 1;
            req.reject(keel_link::RejectReason::Dropped);
            return;
        }
        let binding = Binding { addr, session };
        if method == ADMIN_CHUNK_STATUS.id() {
            if let Ok((_, r)) = req.take(&ADMIN_CHUNK_STATUS) {
                let _ = r.reply(self.status());
            }
        } else if method == CHUNK_REGISTER.id() {
            if let Ok((q, r)) = req.take(&CHUNK_REGISTER) {
                let same_proc = addr.peer == Peer::LOCAL
                    || (binding.session.is_some()
                        && link.peer_name(addr.peer).as_ref() == Some(&q.peer.proc_name));
                let mode = match cluster
                    .node_by_proc(&q.peer.proc_name)
                    .and_then(|id| cluster.node(id))
                    .map(|n| n.lifecycle)
                {
                    Some(crate::NodeLifecycle::Draining) => Some(ChunkMode::Draining),
                    Some(crate::NodeLifecycle::Cordoned | crate::NodeLifecycle::Paused) => {
                        Some(ChunkMode::Cordoned)
                    }
                    Some(
                        crate::NodeLifecycle::Stopped
                        | crate::NodeLifecycle::Stopping
                        | crate::NodeLifecycle::Failed
                        | crate::NodeLifecycle::Deregistered,
                    ) => None,
                    _ => Some(ChunkMode::Active),
                };
                let reply = match mode {
                    Some(mode) if same_proc => self.register(binding, q, mode),
                    _ => ChunkRegisterReply {
                        action: SyncAction::Fenced,
                        ..Default::default()
                    },
                };
                let _ = r.reply(reply);
            }
        } else if method == CHUNK_SYNC.id() {
            if let Ok((q, r)) = req.take(&CHUNK_SYNC) {
                let _ = r.reply(self.sync(binding, q));
            }
        } else if method == CHUNK_SNAPSHOT.id() {
            if let Ok((q, r)) = req.take(&CHUNK_SNAPSHOT) {
                let _ = r.reply(self.snapshot(binding, q));
            }
        } else if method == CHUNK_UNREGISTER.id()
            && let Ok((id, r)) = req.take(&CHUNK_UNREGISTER)
        {
            let ok = if let Some(name) = self.lookup(binding, id)
                && (self.workers[&name].info.mode != ChunkMode::Draining || self.drained(&name))
            {
                self.detach(&name);
                true
            } else {
                false
            };
            let _ = r.reply(ok);
        }
    }
}

// Increment when any field order, nested wire type or interpretation changes.
const CHUNK_IMAGE_VERSION: u8 = 1;
type Changes = VecDeque<Box<ChunkChange>>;

#[derive(serde::Serialize, serde::Deserialize)]
struct ChunkImage<C> {
    version: u8,
    epoch: u64,
    next_id: u64,
    revision: u64,
    changes: C,
    dirty: bool,
    workers: Vec<Worker<i64>>,
    retired: Vec<(Binding, u64)>,
    rejected: u64,
    collect: bool,
    expiry_scan: i64,
    directory: crate::chunk_dir::DirectoryImage,
}

fn offset(now: Instant, stamp: Instant) -> Result<i64, String> {
    let ns = stamp.saturating_duration_since(now).as_nanos() as i128
        - now.saturating_duration_since(stamp).as_nanos() as i128;
    i64::try_from(ns).map_err(|_| "chunk clock outside migration range".into())
}

fn restore(now: Instant, ns: i64) -> Result<Instant, String> {
    let d = Duration::from_nanos(ns.unsigned_abs());
    if ns >= 0 {
        now.checked_add(d)
    } else {
        now.checked_sub(d)
    }
    .ok_or_else(|| "chunk clock cannot be rebased".into())
}

impl<T> Worker<T> {
    fn with_stamp<U>(self, last: U) -> Worker<U> {
        Worker {
            binding: self.binding,
            info: self.info,
            ack: self.ack,
            applied: self.applied,
            stats: self.stats,
            last,
            inventory_start: self.inventory_start,
            sweep_before: self.sweep_before,
            inventory_epoch: self.inventory_epoch,
            rescan: self.rescan,
            drain_epoch: self.drain_epoch,
            ready: self.ready,
            cursor: self.cursor,
            moved: self.moved,
            transfers: self.transfers,
            timed_out: self.timed_out,
        }
    }
}

fn retired_order(
    (b, arena): &(Binding, u64),
) -> (Peer, EpId, Option<(SessionId, Incarnation)>, u64) {
    (b.addr.peer, b.addr.ep, b.session, *arena)
}

impl ChunkService {
    pub(crate) fn migration_export(&self, now: Instant) -> Result<Vec<u8>, String> {
        let mut retired: Vec<_> = self.retired.iter().copied().collect();
        retired.sort_unstable_by_key(retired_order);
        let mut workers = Vec::with_capacity(self.workers.len());
        for w in self.workers.values() {
            if w.info.mode == ChunkMode::Draining || !w.transfers.is_empty() {
                return Err("finish chunk drains before master migration".into());
            }
            if w.binding.addr.peer == Peer::LOCAL || w.binding.session.is_none() {
                return Err("drain the colocated chunk worker before master migration".into());
            }
            workers.push(w.clone().with_stamp(offset(now, w.last)?));
        }
        postcard::to_stdvec(&ChunkImage {
            version: CHUNK_IMAGE_VERSION,
            epoch: self.epoch,
            next_id: self.next_id,
            revision: self.journal.revision,
            changes: &self.journal.changes,
            dirty: self.journal.dirty,
            workers,
            retired,
            rejected: self.rejected,
            collect: self.collect,
            expiry_scan: offset(now, self.expiry_scan)?,
            directory: self.directory.migration_image(),
        })
        .map_err(|e| format!("encode chunk image: {e}"))
    }

    pub(crate) fn migration_import(&mut self, data: &[u8], now: Instant) -> Result<(), String> {
        if data.first() != Some(&CHUNK_IMAGE_VERSION) {
            return Err("unknown chunk image version".into());
        }
        let (image, rest) = postcard::take_from_bytes::<ChunkImage<Changes>>(data)
            .map_err(|e| format!("decode chunk image: {e}"))?;
        if !rest.is_empty()
            || image.epoch == 0
            || matches!(image.next_id, 0 | u64::MAX)
            || image.revision == u64::MAX
            || image.changes.len() as u64 > image.revision
            || (image.changes.is_empty() && (image.revision != 0 || image.next_id != 1))
            || image.retired.len() > MAX_RETIRED + MAX_PAGE / 1024
            || image
                .retired
                .windows(2)
                .any(|p| retired_order(&p[0]) >= retired_order(&p[1]))
            || image
                .retired
                .iter()
                .any(|(b, e)| *e == 0 || (b.addr.peer == Peer::LOCAL) != b.session.is_none())
        {
            return Err("invalid chunk image metadata".into());
        }
        let retired: HashSet<_> = image.retired.into_iter().collect();
        let valid_id = |id: WorkerIdentity| {
            id.router_epoch == image.epoch
                && id.arena_epoch > 0
                && id.worker_id > 0
                && id.worker_id < image.next_id
        };
        let mut workers: BTreeMap<String, Worker> = BTreeMap::new();
        let mut roster = 0;
        let mut ids = HashSet::new();
        let mut live = HashMap::new();
        for w in image.workers {
            let id = w.info.identity;
            let p = &w.info.peer;
            roster += peer_bytes(p);
            let valid_seq = |seq: u64| seq != 0 && seq <= w.ack;
            if roster > MAX_PAGE / 2
                || p.proc_name.is_empty()
                || p.capacity_bytes == 0
                || w.info.capacity.free_bytes > p.capacity_bytes
                || workers
                    .last_key_value()
                    .is_some_and(|(name, _)| name >= &p.proc_name)
                || w.binding.addr.ep != EpId::of(&p.ep_name)
                || w.binding.addr.peer == Peer::LOCAL
                || w.binding.session.is_none()
                || retired.contains(&(w.binding, id.arena_epoch))
                || !valid_id(id)
                || !ids.insert(id.worker_id)
                || w.applied > image.revision
                || w.ack == u64::MAX
                || matches!(w.drain_epoch, 0 | u64::MAX)
                || w.info.mode == ChunkMode::Draining
                || w.ready
                || !w.transfers.is_empty()
                || w.inventory_start.is_some_and(|(seq, _)| {
                    !valid_seq(seq) || w.inventory_epoch.is_some() || w.sweep_before.is_some()
                })
                || w.sweep_before
                    .is_some_and(|seq| !valid_seq(seq) || w.inventory_epoch.is_none())
            {
                return Err("invalid chunk worker or report position".into());
            }
            live.insert(id, (p.capacity_bytes, w.ack));
            let last = restore(now, w.last)?;
            workers.insert(p.proc_name.clone(), w.with_stamp(last));
        }
        let directory = ChunkDirectory::migration_restore(
            image.directory,
            &live,
            image.epoch,
            image.next_id,
            image.collect,
        )?;
        let mut bytes = 0;
        let mut removed = HashSet::new();
        let mut seen_keys = HashSet::new();
        // Reverse replay checks the last write for each key. A historical
        // owner absent from the roster needs a later removal in this suffix.
        for change in image.changes.iter().rev() {
            bytes += Journal::cost(change);
            let valid = match change.as_ref() {
                ChunkChange::Peer(w) => {
                    valid_id(w.identity)
                        && !w.peer.proc_name.is_empty()
                        && w.peer.capacity_bytes > 0
                        && peer_bytes(&w.peer) <= MAX_PAGE / 2
                        && (removed.contains(&w.identity)
                            || workers.get(&w.peer.proc_name).is_some_and(|worker| {
                                worker.info.identity == w.identity
                                    && worker.info.peer.capacity_bytes == w.peer.capacity_bytes
                                    && worker.info.peer.arena_desc == w.peer.arena_desc
                                    && worker.info.peer.fabric_addr == w.peer.fabric_addr
                            }))
                }
                ChunkChange::RemovePeer(id) => {
                    valid_id(*id) && !live.contains_key(id) && removed.insert(*id)
                }
                ChunkChange::Upsert(key, loc) | ChunkChange::Remove(key, loc) => {
                    let visible = matches!(change.as_ref(), ChunkChange::Upsert(..))
                        && live.contains_key(&loc.worker);
                    valid_id(loc.worker)
                        && (live.contains_key(&loc.worker) || removed.contains(&loc.worker))
                        && (!seen_keys.insert(*key)
                            || directory.location(key) == visible.then_some(*loc))
                        && loc.len > 0
                        && loc.generation > 0
                        && loc
                            .offset
                            .checked_add(u64::from(loc.len))
                            .is_some_and(|end| {
                                live.get(&loc.worker)
                                    .is_none_or(|(capacity, _)| end <= *capacity)
                            })
                }
            };
            if bytes > MAX_LOG || !valid {
                return Err("invalid chunk journal".into());
            }
        }
        *self = Self {
            directory,
            epoch: image.epoch,
            next_id: image.next_id,
            journal: Journal {
                revision: image.revision,
                changes: image.changes,
                bytes,
                dirty: image.dirty,
            },
            workers,
            retired,
            rejected: image.rejected,
            collect: image.collect,
            expiry_scan: restore(now, image.expiry_scan)?,
        };
        Ok(())
    }

    /// Endpoints on the same surviving Link share its authenticated session.
    /// A retired arena fence is scoped to that incarnation too.
    pub(crate) fn migration_rebind(
        &mut self,
        remap: &HashMap<Addr, Addr>,
        link: &Link,
    ) -> Result<(), String> {
        let mut peers = HashMap::new();
        for (old, new) in remap {
            if old.peer == Peer::LOCAL {
                continue;
            }
            if peers
                .insert(old.peer, new.peer)
                .is_some_and(|p| p != new.peer)
            {
                return Err("ambiguous chunk peer mapping".into());
            }
        }
        let bind = |old: Binding| -> Result<Binding, String> {
            let peer = *peers
                .get(&old.addr.peer)
                .ok_or("missing chunk peer mapping")?;
            let addr = Addr {
                peer,
                ep: old.addr.ep,
            };
            let session = link.session(peer).ok_or("missing chunk worker session")?;
            if old.session.is_none_or(|(_, inc)| inc != session.1)
                || remap.get(&old.addr).is_some_and(|mapped| *mapped != addr)
            {
                return Err("chunk worker incarnation or endpoint changed".into());
            }
            Ok(Binding {
                addr,
                session: Some(session),
            })
        };
        let mut bindings = Vec::new();
        for (name, w) in &self.workers {
            let binding = bind(w.binding)?;
            if link.peer_name(binding.addr.peer).as_ref() != Some(name) {
                return Err("chunk worker process changed".into());
            }
            bindings.push(binding);
        }
        let mut retired = HashSet::new();
        for &(b, epoch) in &self.retired {
            // Retired local endpoints disappear with the source process.
            if b.addr.peer != Peer::LOCAL {
                retired.insert((bind(b)?, epoch));
            }
        }
        for (w, binding) in self.workers.values_mut().zip(bindings) {
            w.binding = binding;
        }
        self.retired = retired;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn journal_overwrite_requires_resnapshot_but_does_not_revoke_report_ack() {
        let mut log = Journal::default();
        // Account for a full log without allocating a production-sized buffer.
        let change = ChunkChange::RemovePeer(WorkerIdentity::default());
        log.append(change.clone());
        log.bytes = MAX_LOG;
        log.append(change.clone());
        let mut reply = ChunkSyncReply {
            ack_report_seq: 7,
            ..Default::default()
        };
        log.fill(&mut reply);
        assert_eq!(reply.ack_report_seq, 7);
        assert_eq!(reply.action, SyncAction::Resnapshot);
        assert!(reply.changes.is_empty());
        let mut reply = ChunkSyncReply {
            from_revision: 1,
            ..Default::default()
        };
        log.fill(&mut reply);
        assert_eq!(reply.to_revision, 2);
        assert_eq!(reply.changes, [change]);
    }

    fn worker(service: &mut ChunkService, binding: Binding, arena_epoch: u64) -> WorkerIdentity {
        service
            .register(
                binding,
                ChunkRegisterReq {
                    peer: ChunkPeerWire {
                        proc_name: "worker".into(),
                        ep_name: "pp".into(),
                        link_addr: None,
                        fabric_addr: "unix:test".into(),
                        arena_desc: vec![1, 2],
                        capacity_bytes: 1024,
                        free_bytes: 1024,
                    },
                    arena_epoch,
                },
                ChunkMode::Active,
            )
            .identity
    }

    fn publish(identity: WorkerIdentity, seq: u64, inventory: Inventory) -> ChunkSyncRequest {
        ChunkSyncRequest {
            identity,
            report_seq: seq,
            drain_epoch: 1,
            inventory,
            mutations: vec![ChunkMutation::Publish {
                source_drain_epoch: 0,
                key: [1; 16],
                generation: seq,
                offset: 64,
                len: 16,
                expected: None,
            }],
            ..Default::default()
        }
    }

    #[test]
    fn migration_rebind_preserves_inventory_and_retries_on_a_live_session() {
        use keel_link::{DialSpec, LinkAddr, LinkConfig};
        let target = Link::new(LinkConfig {
            name: "target".into(),
            listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
            ..Default::default()
        })
        .unwrap();
        let client = Link::new(LinkConfig {
            name: "worker".into(),
            ..Default::default()
        })
        .unwrap();
        client
            .dial(DialSpec {
                name: "target".into(),
                addr: target.local_addr().unwrap(),
                retry: Default::default(),
            })
            .unwrap();
        let new_peer = target.peer("worker");
        let deadline = Instant::now() + Duration::from_secs(3);
        while target.session(new_peer).is_none() {
            client.poll();
            target.poll();
            assert!(Instant::now() < deadline);
        }
        let old = Binding {
            addr: Addr {
                peer: Peer(new_peer.0 + 10),
                ep: EpId::of("pp"),
            },
            session: Some((SessionId(19), client.incarnation())),
        };
        let mut source = ChunkService::default();
        let first = worker(&mut source, old, 1);
        source.sync(old, publish(first, 1, Inventory::Complete));
        source.detach("worker");
        let id = worker(&mut source, old, 2);
        let request = publish(id, 1, Inventory::Begin);
        let reply = source.sync(old, request.clone());
        let start = Instant::now() - Duration::from_secs(1);
        let bytes = source.migration_export(start).unwrap();
        let mut shadow = ChunkService::default();
        let base = start + Duration::from_secs(8);
        shadow.migration_import(&bytes, base).unwrap();
        assert_eq!(shadow.status(), source.status());
        assert_eq!(shadow.migration_export(base).unwrap(), bytes);
        assert_eq!(
            shadow.workers["worker"].last,
            source.workers["worker"].last + Duration::from_secs(8)
        );
        assert_eq!(
            shadow.next_expiry_scan().unwrap(),
            source.next_expiry_scan().unwrap() + Duration::from_secs(8)
        );
        assert!(shadow.journal.dirty && shadow.pending());
        assert!(shadow.migration_rebind(&HashMap::new(), &target).is_err());
        assert_eq!(shadow.workers["worker"].binding, old);
        let node = Addr {
            peer: old.addr.peer,
            ep: EpId::of("node"),
        };
        let remap = HashMap::from([(
            node,
            Addr {
                peer: new_peer,
                ..node
            },
        )]);
        shadow.migration_rebind(&remap, &target).unwrap();
        let bound = shadow.workers["worker"].binding;
        assert_eq!(bound.session, target.session(new_peer));
        assert!(shadow.retired.contains(&(bound, 1)));
        shadow.disconnect(old.addr.peer, SessionId(19));
        assert_eq!(
            shadow.sync(old, request.clone()).action,
            SyncAction::ReRegister
        );
        assert_eq!(shadow.sync(bound, request), reply);
        assert_eq!(shadow.status().revision, source.status().revision);
        while shadow.directory.collect(1) {}
        assert_eq!(shadow.directory.location(&[1; 16]).unwrap().worker, id);
        assert_eq!(
            shadow
                .sync(bound, publish(id, 2, Inventory::End))
                .ack_report_seq,
            2
        );
        assert_eq!(shadow.workers["worker"].inventory_epoch, Some(1));
    }

    #[test]
    fn migration_rejects_invalid_images_atomically_and_blocks_drains() {
        let mut source = ChunkService::default();
        let binding = Binding {
            addr: Addr {
                peer: Peer(1),
                ep: EpId::of("pp"),
            },
            session: Some((SessionId(2), Incarnation(3))),
        };
        let id = worker(&mut source, binding, 1);
        source.sync(binding, publish(id, 1, Inventory::Complete));
        let now = Instant::now();
        let data = source.migration_export(now).unwrap();
        let mut image: ChunkImage<Changes> = postcard::from_bytes(&data).unwrap();
        image.workers[0].ack = 0;
        let mut target = ChunkService::default();
        let prior = target.status();
        for invalid in [
            postcard::to_stdvec(&image).unwrap(),
            data[..data.len() - 1].to_vec(),
            [data.as_slice(), &[0]].concat(),
        ] {
            assert!(target.migration_import(&invalid, now).is_err());
            assert_eq!(target.status(), prior);
        }
        source.mode("worker", ChunkMode::Draining);
        assert!(source.migration_export(now).is_err());
    }
}
