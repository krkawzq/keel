//! Worker-side view of the cluster chunk cache.
//!
//! Each worker keeps a mirror of the router's directory: which worker holds each chunk and
//! where in that worker's arena. The mirror is updated asynchronously by router deltas, so
//! it may lag. Lookups never leave the process except for the one-sided reads that fetch a
//! chunk from its holder. The reader falls back to local encoding on any failure;
//! only evidence of an obsolete location is sent to the directory.
//!
//! Chunks are content addressed and tokenization is deterministic, so a stale mirror only
//! costs a fallback to encoding. It never changes the token ids.

mod gather;
mod mirror;
mod peer;
mod spill;
mod staging;
#[cfg(test)]
mod tests;

use crate::{CapacityReport, ChunkMutation};
use gather::RemoteState;
use peer::{Connector, PeerEntry};
use spill::Spills;
use staging::StagingPool;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use std::time::{Duration, Instant};

use keel_transport::{
    Batch, Fabric, HostOpts, Loc, Op, Peer, PeerAddr, Region, RegionDesc, RemoteRegion, Status,
    SubmitOpts, Ticket, Transfer,
};
use parking_lot::{Mutex, RwLock};

use crate::arena::{
    ArenaStats, ArenaStore, DEFAULT_QUARANTINE, HEADER_BYTES, REPORT_CAP, SLOT_CLASSES, SlotRef,
    TRAILER_BYTES, decode_slot, entry_total_bytes,
};
use crate::{ChunkEntry, ChunkKey, ChunkStore, LookupItem, PendingLookup};

/// Default minimum payload size (excluding the slot header and trailer) eligible for remote
/// RDMA gather. Smaller chunks are cheaper to BPE-encode locally than to fetch over the network.
pub const DEFAULT_MIN_REMOTE_GATHER_BYTES: usize = 512;

/// Default number of reusable host staging buffers kept registered per store.
const DEFAULT_STAGING_POOL_SLOTS: usize = 8;
/// Default size of each pre-registered host staging buffer.
const DEFAULT_STAGING_SLOT_BYTES: u64 = 2 << 20;
/// Upper bound on pending outbound spills before new spills are dropped non-blockingly.
const SPILL_QUEUE_CAP: usize = 4096;

/// Where a chunk lives: the worker that published it and the slot offset in its arena.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Holder {
    pub proc: String,
    pub generation: u64,
    pub arena_epoch: u64,
    pub offset: u64,
    pub len: u32,
}

/// How a peer worker is reached and where its arena lives. `fabric_addr` is the
/// [`PeerAddr`] string of the peer's transport control channel and `arena` the encoded
/// [`RegionDesc`] of its arena.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeerInfo {
    pub proc: String,
    pub arena_epoch: u64,
    pub fabric_addr: String,
    pub arena: Vec<u8>,
}

/// Outbound chunk spill queued when the local arena is saturated or above high watermark
/// and another peer has free capacity.
#[derive(Clone, Debug)]
pub struct ChunkSpill {
    pub target_proc: String,
    pub target_epoch: u64,
    pub reserved_bytes: u64,
    pub key: ChunkKey,
    pub entry: ChunkEntry,
}

/// Local observations and publications, drained periodically for the router.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ChunkReport {
    pub mutations: Vec<ChunkMutation>,
    pub overflow: bool,
    pub has_more: bool,
    pub touch: Vec<ChunkKey>,
    /// Confirmed stale observations only, conditional on the entire location.
    pub miss: Vec<(ChunkKey, Holder)>,
    pub free_bytes: u64,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SharedStats {
    pub arena: ArenaStats,
    pub remote_hits: u64,
    pub remote_misses: u64,
    pub mirror_entries: usize,
    pub staging_pool_allocs: u64,
    pub staging_pool_reuses: u64,
    pub staging_pool_fallbacks: u64,
    pub spills_enqueued: u64,
    pub spills_dropped: u64,
    pub remote_skipped_small: u64,
    pub staging_bytes: u64,
    pub staging_inflight_bytes: u64,
    pub staging_retired_bytes: u64,
    pub spill_pending_bytes: u64,
    pub remote_timeouts: u64,
    pub remote_unavailable: u64,
    pub remote_exhausted: u64,
    pub remote_transport_errors: u64,
    pub remote_invalid: u64,
    pub remote_check_failed: u64,
    pub remote_reused_tokens: u64,
    pub remote_wait_ns: u64,
    pub journal_overflows: u64,
    pub pending_report_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RemoteCacheLimits {
    pub max_staging_bytes: u64,
    pub max_inflight_bytes: u64,
    pub max_peer_inflight_bytes: u64,
    pub max_gather_bytes: u64,
    pub max_gather_chunks: usize,
    pub max_spill_bytes: u64,
    pub max_pending_report_bytes: usize,
}
impl Default for RemoteCacheLimits {
    fn default() -> Self {
        Self {
            max_staging_bytes: 64 << 20,
            max_inflight_bytes: 64 << 20,
            max_peer_inflight_bytes: 16 << 20,
            max_gather_bytes: 4 << 20,
            max_gather_chunks: 2048,
            max_spill_bytes: 32 << 20,
            max_pending_report_bytes: 16 << 20,
        }
    }
}

pub struct SharedChunkStore {
    remote: Arc<RemoteState>,
    remote_enabled: AtomicBool,
    fabric: Arc<Fabric>,
    proc_name: String,
    fabric_addr: String,
    arena: ArenaStore,
    arena_desc: RegionDesc,
    arena_epoch: u64,
    peers: RwLock<HashMap<String, Arc<PeerEntry>>>,
    connector: Connector,
    staging: Arc<StagingPool>,
    spills: Mutex<Spills>,
    tuning: RwLock<(Duration, usize, RemoteCacheLimits)>,
}

impl SharedChunkStore {
    pub fn new(
        fabric: Arc<Fabric>,
        proc_name: String,
        fabric_addr: String,
        budget_bytes: u64,
        fetch_timeout: Duration,
    ) -> Result<Self, keel_transport::Error> {
        use std::io::Read;
        let mut nonce = [0u8; 8];
        std::fs::File::open("/dev/urandom")
            .and_then(|mut f| f.read_exact(&mut nonce))
            .map_err(|e| keel_transport::Error::Io(e.to_string()))?;
        let arena_epoch = u64::from_ne_bytes(nonce).max(1);
        let quarantine = DEFAULT_QUARANTINE.max(fetch_timeout.saturating_mul(2));
        let arena = ArenaStore::new(&fabric, budget_bytes, quarantine)?;
        let limits = RemoteCacheLimits::default();
        let arena_desc = arena.export(&fabric, arena_epoch, limits.max_pending_report_bytes)?;
        Ok(Self {
            remote: Arc::default(),
            remote_enabled: AtomicBool::new(true),
            fabric,
            proc_name,
            fabric_addr,
            arena,
            arena_desc,
            arena_epoch,
            peers: RwLock::default(),
            connector: Connector::default(),
            staging: Arc::new(StagingPool::new(
                DEFAULT_STAGING_POOL_SLOTS,
                DEFAULT_STAGING_SLOT_BYTES,
            )),
            spills: Mutex::default(),
            tuning: RwLock::new((fetch_timeout, DEFAULT_MIN_REMOTE_GATHER_BYTES, limits)),
        })
    }
    pub fn with_min_remote_gather_bytes(mut self, bytes: usize) -> Self {
        self.tuning.get_mut().1 = bytes;
        self
    }
    pub fn with_high_watermark(mut self, ratio: f64) -> Self {
        self.arena = self.arena.with_high_watermark(ratio);
        self
    }
    pub fn with_staging_pool(mut self, max_slots: usize, slot_bytes: u64) -> Self {
        self.staging = Arc::new(StagingPool::new(max_slots, slot_bytes));
        self
    }
    pub fn with_limits(mut self, limits: RemoteCacheLimits) -> Self {
        self.arena
            .set_journal_limit(limits.max_pending_report_bytes);
        self.tuning.get_mut().2 = limits;
        self
    }
    /// Existing tickets retain their deadlines. The exported arena fixes
    /// the maximum safe lifetime of a remote read.
    pub fn retune(
        &self,
        timeout: Duration,
        minimum: usize,
        limits: RemoteCacheLimits,
    ) -> Result<(), String> {
        if timeout > self.arena.quarantine() / 2 {
            return Err("chunk fetch timeout exceeds half the arena quarantine".into());
        }
        self.arena
            .set_journal_limit(limits.max_pending_report_bytes);
        *self.tuning.write() = (timeout, minimum, limits);
        Ok(())
    }
    pub fn proc_name(&self) -> &str {
        &self.proc_name
    }
    pub fn arena_epoch(&self) -> u64 {
        self.arena_epoch
    }
    pub fn peer_info(&self) -> PeerInfo {
        PeerInfo {
            proc: self.proc_name.clone(),
            arena_epoch: self.arena_epoch,
            fabric_addr: self.fabric_addr.clone(),
            arena: self.arena_desc.to_bytes(),
        }
    }
    pub fn arena(&self) -> &ArenaStore {
        &self.arena
    }
    pub fn free_bytes(&self) -> u64 {
        self.arena.free_bytes()
    }

    /// Freeze admission while preserving reads and existing generation handles.
    pub fn set_writable(&self, enabled: bool) {
        self.arena.set_writable(enabled)
    }
    pub fn set_remote_enabled(&self, enabled: bool) {
        self.remote_enabled.store(enabled, Ordering::Release);
    }
    pub fn evict_if_current(&self, key: ChunkKey, generation: u64) -> bool {
        self.arena.evict_if_current(key, generation)
    }
    pub fn read_resident(&self, key: ChunkKey, generation: u64) -> Option<ChunkEntry> {
        self.arena.read_entry(&key, Some(generation))
    }

    pub fn remove_peer(&self, proc: &str) {
        self.peers.write().remove(proc);
        self.spills.lock().remove_peer(proc);
        self.remote.mirror.remove_peer(proc);
    }
    /// A different registration gets a fresh connection state. The previous
    /// state's asynchronous callbacks cannot mutate the replacement.
    pub fn apply_peers(&self, peers: &[PeerInfo]) {
        for info in peers {
            if info.proc == self.proc_name {
                continue;
            }
            let old = self.peers.read().get(&info.proc).cloned();
            if let Some(old) = old {
                if old.info == *info {
                    continue;
                }
                if old.info.arena_epoch != info.arena_epoch {
                    self.remove_peer(&info.proc);
                }
            }
            let entry = Arc::new(PeerEntry::new(info.clone()));
            self.connector.ready(&self.fabric, &entry);
            self.peers.write().insert(info.proc.clone(), entry);
        }
    }
    pub fn replace_peers(&self, peers: &[PeerInfo]) {
        let keep: std::collections::HashSet<_> = peers.iter().map(|p| p.proc.as_str()).collect();
        let departed: Vec<_> = self
            .peers
            .read()
            .keys()
            .filter(|p| !keep.contains(p.as_str()))
            .cloned()
            .collect();
        for name in departed {
            self.remove_peer(&name);
        }
        self.apply_peers(peers);
    }
    pub fn peer_ready(&self, proc: &str) -> bool {
        self.peers
            .read()
            .get(proc)
            .is_some_and(|p| self.connector.ready(&self.fabric, p).is_some())
    }

    /// Changes affect discoverability only. The controller applies contiguous
    /// revisions and separately orders any physical eviction by generation.
    pub fn apply_delta(&self, snapshot: bool, adds: Vec<(ChunkKey, Holder)>, removes: &[ChunkKey]) {
        self.remote.mirror.apply(snapshot, adds, removes)
    }
    pub fn holder(&self, key: &ChunkKey) -> Option<Holder> {
        self.remote.mirror.get(key).map(|h| (*h).clone())
    }
    /// Keep changes from the start of a key-ordered inventory scan until
    /// after the final page. Replaying them converges despite concurrent writes.
    pub fn begin_inventory(&self) {
        self.arena.begin_inventory();
    }
    pub fn inventory_page(
        &self,
        after: Option<ChunkKey>,
        limit: usize,
    ) -> Vec<(ChunkKey, SlotRef)> {
        self.arena.inventory_page(after, limit)
    }
    pub fn pending_count(&self) -> usize {
        let (n, _, overflow) = self.arena.journal_stats();
        n.max(usize::from(overflow))
    }
    pub fn drain_report(&self) -> ChunkReport {
        self.drain_report_batch(usize::MAX)
    }
    /// The caller retains the returned batch until the router acknowledges it.
    pub fn drain_report_batch(&self, max_items: usize) -> ChunkReport {
        let (mutations, overflow, mut has_more) = self.arena.drain_batch(max_items);
        let mut left = max_items - mutations.len();
        let mut miss = Vec::new();
        {
            let mut queue = self.remote.misses.lock();
            if !queue.is_empty() {
                let take = left.min(queue.len());
                for (k, h) in queue.drain(..take) {
                    if self.remote.mirror.get(&k).is_none() {
                        miss.push((k, h));
                    }
                }
                has_more |= !queue.is_empty();
            }
        }
        left -= miss.len();
        let mut touch = self.arena.drain_touched();
        touch.truncate(left);
        touch.extend(
            std::mem::take(&mut *self.remote.touches.lock())
                .into_iter()
                .take(left - touch.len()),
        );
        ChunkReport {
            mutations,
            overflow,
            has_more,
            touch,
            miss,
            free_bytes: self.free_bytes(),
        }
    }

    pub fn stats(&self) -> SharedStats {
        let (n, journal_overflows, _) = self.arena.journal_stats();
        let (staging_bytes, staging_inflight_bytes, staging_retired_bytes) = {
            let s = self.staging.state.lock();
            (s.allocated, s.inflight, s.retired)
        };
        let spills = self.spills.lock();
        SharedStats {
            arena: self.arena.stats(),
            remote_hits: self.remote.remote_hits.load(Ordering::Relaxed),
            remote_misses: self.remote.remote_misses.load(Ordering::Relaxed),
            mirror_entries: self.remote.mirror.len(),
            staging_pool_allocs: self.staging.allocs.load(Ordering::Relaxed),
            staging_pool_reuses: self.staging.reuses.load(Ordering::Relaxed),
            staging_pool_fallbacks: self.staging.fallbacks.load(Ordering::Relaxed),
            spills_enqueued: spills.enqueued,
            spills_dropped: spills.dropped,
            remote_skipped_small: self.remote.remote_skipped_small.load(Ordering::Relaxed),
            staging_bytes,
            staging_inflight_bytes,
            staging_retired_bytes,
            spill_pending_bytes: spills.reserved,
            remote_timeouts: self.remote.timeouts.load(Ordering::Relaxed),
            remote_unavailable: self.remote.unavailable.load(Ordering::Relaxed),
            remote_exhausted: self.remote.exhausted.load(Ordering::Relaxed),
            remote_transport_errors: self.remote.transport_errors.load(Ordering::Relaxed),
            remote_invalid: self.remote.invalid.load(Ordering::Relaxed),
            remote_check_failed: self.remote.check_failed.load(Ordering::Relaxed),
            remote_reused_tokens: self.remote.reused_tokens.load(Ordering::Relaxed),
            remote_wait_ns: self.remote.wait_ns.load(Ordering::Relaxed),
            journal_overflows,
            pending_report_bytes: (n * size_of::<ChunkMutation>()) as u64,
        }
    }
}
