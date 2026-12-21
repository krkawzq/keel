//! Region-backed chunk store.
//!
//! Every entry lives in one fixed-size slot inside a single host region registered with the
//! transport, so peers can read it one-sidedly. The region is partitioned into uniform slabs
//! that are assigned to size classes on demand and returned to the shared free-slab pool once
//! all of their slots are idle and past quarantine.
//!
//! Eviction immediately prevents new remote admissions. A retiring slot enters
//! quarantine only once the final transport read guard releases it.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use keel_transport::{Error as TransportError, Fabric, HostOpts, Region};
use parking_lot::Mutex;

mod journal;
use journal::Journal;
pub use journal::{CapacityReport, ChunkMutation, MigrationHold};

use crate::{ChunkClass, ChunkEntry, ChunkKey, ChunkStore};

/// Slot sizes, smallest first. All are multiples of 4 KiB so that every slot offset is
/// page aligned for the transport.
pub const SLOT_CLASSES: [usize; 6] = [4 << 10, 16 << 10, 64 << 10, 256 << 10, 1 << 20, 4 << 20];
/// Slot header: key (16), ids length (4), media length (4), chunk byte length (8),
/// class (1), reserved (7).
pub const HEADER_BYTES: usize = 40;
/// 64-bit blake3 checksum appended after the slot payload to detect torn one-sided reads.
pub const TRAILER_BYTES: usize = 8;
pub const DEFAULT_QUARANTINE: Duration = Duration::from_secs(2);
/// Fraction of arena capacity above which writes proactively move the oldest entries into
/// quarantine so free slots replenish before the arena stalls.
pub const DEFAULT_HIGH_WATERMARK: f64 = 0.85;
/// Bound on entries pre-evicted per insert to keep write latency O(1).
const PRE_EVICT_BATCH: usize = 4;
/// Bound on hit keys buffered between two reports; excess hits only lose their recency signal.
const TOUCH_CAP: usize = 1 << 16;
/// Bound on eviction, publication, and miss reports buffered between two router drains.
pub(crate) const REPORT_CAP: usize = 1 << 16;

/// Location of a resident chunk inside the arena region.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotRef {
    pub offset: u64,
    /// Immutable for the lifetime of this physical instance, including on LRU hits.
    pub generation: u64,
    /// Occupied bytes including framing.
    pub len: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ArenaStats {
    pub hits: u64,
    pub misses: u64,
    pub inserts: u64,
    pub evictions: u64,
    pub rejected: u64,
    pub entries: usize,
    pub used_bytes: u64,
    pub capacity_bytes: u64,
    pub free_bytes: u64,
}

#[derive(Clone, Copy)]
struct Resident {
    class: usize,
    slab: u32,
    slot: u32,
    len: u32,
    generation: u64,
    last_access: u64,
    holds: usize,
}

struct Slab {
    class: usize,
    total_slots: u32,
    free: Vec<u32>,
    live: u32,
    pinned: u32,
    quarantined: u32,
    slot_keys: Box<[Option<ChunkKey>]>,
}

impl Slab {
    fn new(class: usize, slab_bytes: usize) -> Self {
        let total_slots = (slab_bytes / SLOT_CLASSES[class]) as u32;
        Self {
            class,
            total_slots,
            free: (0..total_slots).rev().collect(),
            live: 0,
            pinned: 0,
            quarantined: 0,
            slot_keys: vec![None; total_slots as usize].into_boxed_slice(),
        }
    }
}

#[derive(Default)]
struct ClassState {
    /// Keep the minimum (free slots, id) outside the tree. Repeated inserts decrease
    /// its free count, so it stays the minimum until full.
    active: Option<(usize, u32)>,
    available: BTreeSet<(usize, u32)>,
    quarantined: usize,
    total_slots: usize,
    pinned: usize,
    /// Evictable slots of this class ordered by recency.
    lru: BTreeSet<(u64, ChunkKey)>,
}

impl ClassState {
    fn forget_free(&mut self, slot: (usize, u32)) {
        if self.active == Some(slot) {
            self.active = self.available.pop_first();
        } else {
            self.available.remove(&slot);
        }
    }

    fn track_free(&mut self, slot: (usize, u32)) {
        if let Some(active) = self.active.as_mut() {
            let queued = if slot < *active {
                std::mem::replace(active, slot)
            } else {
                slot
            };
            self.available.insert(queued);
        } else {
            self.active = Some(slot);
        }
    }
}

struct State {
    index: HashMap<ChunkKey, Resident>,
    classes: [ClassState; SLOT_CLASSES.len()],
    /// Evictable entries ordered by recency across all size classes.
    global_lru: BTreeSet<(u64, ChunkKey)>,
    slabs: Vec<Option<Slab>>,
    free_slabs: Vec<u32>,
    /// Quarantined `(since, slab_id, slot_idx)` in FIFO expiration order.
    quarantine: VecDeque<(Instant, u32, u32)>,
    clock: u64,
    writable: bool,
    journal: Option<Journal>,
    readers: HashMap<(u32, u32), usize>,
    evicted: Vec<ChunkKey>,
    touched: Vec<ChunkKey>,
    hits: u64,
    misses: u64,
    inserts: u64,
    evictions: u64,
    rejected: u64,
    used_bytes: u64,
    live_slot_bytes: u64,
    quarantined_slot_bytes: u64,
}

pub struct ArenaStore {
    region: Region,
    base: *mut u8,
    slab_bytes: usize,
    capacity_bytes: u64,
    quarantine: Duration,
    high_watermark: f64,
    state: Arc<Mutex<State>>,
}

// SAFETY: `base` points into `region`, which this struct owns and which stays mapped for its
// whole lifetime. Local access to a slot happens only under `state`'s lock. Remote readers
// hold read guards through transport completion and cannot alias a reallocated slot.
unsafe impl Send for ArenaStore {}
unsafe impl Sync for ArenaStore {}

impl ArenaStore {
    /// Allocates one registered host region of up to `budget_bytes`, divided into uniform slabs
    /// allocated to size classes on demand.
    ///
    /// Slab size adapts to `budget_bytes`: large budgets use 4 MiB slabs (supporting all size
    /// classes), while small budgets choose a smaller class-aligned slab so multiple slabs stay
    /// available for small tests and constrained deployments.
    pub fn new(
        fabric: &Fabric,
        budget_bytes: u64,
        quarantine: Duration,
    ) -> Result<Self, TransportError> {
        let min_slot = SLOT_CLASSES[0] as u64;
        if budget_bytes < min_slot {
            return Err(TransportError::Invalid(format!(
                "chunk arena budget {budget_bytes} is smaller than the smallest slot class"
            )));
        }
        let slab_bytes = choose_slab_bytes(budget_bytes);
        let num_slabs = u32::try_from(budget_bytes / slab_bytes as u64)
            .map_err(|_| TransportError::Invalid("arena slab count exceeds u32".into()))?;
        let capacity_bytes = u64::from(num_slabs) * slab_bytes as u64;
        let region = fabric.alloc_host(capacity_bytes, HostOpts::default())?;
        let base_ptr = region
            .host_ptr()
            .ok_or_else(|| TransportError::Invalid("chunk arena must be host memory".into()))?;
        let state = State {
            index: HashMap::new(),
            classes: std::array::from_fn(|_| ClassState::default()),
            global_lru: BTreeSet::new(),
            slabs: (0..num_slabs).map(|_| None).collect(),
            free_slabs: (0..num_slabs).rev().collect(),
            quarantine: VecDeque::new(),
            clock: 0,
            writable: true,
            journal: None,
            readers: HashMap::new(),
            evicted: Vec::new(),
            touched: Vec::new(),
            hits: 0,
            misses: 0,
            inserts: 0,
            evictions: 0,
            rejected: 0,
            used_bytes: 0,
            live_slot_bytes: 0,
            quarantined_slot_bytes: 0,
        };
        Ok(Self {
            region,
            base: base_ptr,
            slab_bytes,
            capacity_bytes,
            quarantine,
            high_watermark: DEFAULT_HIGH_WATERMARK,
            state: Arc::new(Mutex::new(state)),
        })
    }

    pub fn new_default(fabric: &Fabric, budget_bytes: u64) -> Result<Self, TransportError> {
        Self::new(fabric, budget_bytes, DEFAULT_QUARANTINE)
    }

    /// Configures the soft high-watermark ratio in `(0.0, 1.0]` used for proactive quarantine
    /// pre-eviction and capacity pressure reporting. Setting `1.0` disables pre-eviction.
    pub fn with_high_watermark(mut self, ratio: f64) -> Self {
        self.high_watermark = ratio.clamp(0.1, 1.0);
        self
    }

    /// The registered region; peers address slots inside it by offset.
    pub fn region(&self) -> &Region {
        &self.region
    }

    /// Size of one slab in bytes.
    pub fn slab_bytes(&self) -> usize {
        self.slab_bytes
    }

    /// Quarantine grace period before freed slots become eligible for reuse.
    pub fn quarantine(&self) -> Duration {
        self.quarantine
    }

    /// Total capacity of the arena in bytes.
    pub fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }

    /// Payload + header bytes currently occupied by resident entries.
    pub fn used_bytes(&self) -> u64 {
        self.state.lock().used_bytes
    }

    /// Allocatable bytes currently available across idle slots and unassigned slabs.
    pub fn free_bytes(&self) -> u64 {
        let mut st = self.state.lock();
        self.reclaim_expired(&mut st, Instant::now());
        self.free_bytes_locked(&st)
    }

    /// Fraction of arena capacity currently occupied by resident or quarantined slots.
    pub fn utilization_ratio(&self) -> f64 {
        let mut st = self.state.lock();
        self.reclaim_expired(&mut st, Instant::now());
        self.utilization_ratio_locked(&st)
    }

    /// Whether arena utilization has reached or exceeded the configured high watermark.
    pub fn is_above_high_watermark(&self) -> bool {
        self.utilization_ratio() >= self.high_watermark
    }

    /// Slot size in bytes required to store `entry`, or `None` if it does not fit any class
    /// supported by this arena's slab size.
    pub fn required_slot_bytes(&self, entry: &ChunkEntry) -> Option<u64> {
        let total = entry_total_bytes(entry)?;
        let class = self.class_for(total)?;
        Some(SLOT_CLASSES[class] as u64)
    }

    /// Stores `entry` under `key`, returning where it now lives. An entry already present is
    /// only refreshed. Returns `None` when no slot can be made available right now.
    pub fn put_entry(&self, key: ChunkKey, entry: &ChunkEntry) -> Option<SlotRef> {
        self.put_entry_checked(key, entry)
            .map(|(slot_ref, _)| slot_ref)
    }

    /// Stores `entry` under `key` atomically under a single lock, returning `(slot_ref, true)`
    /// if newly inserted or `(slot_ref, false)` if already resident and only refreshed.
    pub fn put_entry_checked(&self, key: ChunkKey, entry: &ChunkEntry) -> Option<(SlotRef, bool)> {
        self.store(key, entry, false)
    }

    pub(crate) fn store(
        &self,
        key: ChunkKey,
        entry: &ChunkEntry,
        incoming: bool,
    ) -> Option<(SlotRef, bool)> {
        self.store_locked(&mut self.state.lock(), key, entry, incoming)
    }
    fn store_locked(
        &self,
        st: &mut State,
        key: ChunkKey,
        entry: &ChunkEntry,
        incoming: bool,
    ) -> Option<(SlotRef, bool)> {
        if !st.writable || (incoming && !valid_media(&entry.media, entry.ids.len())) {
            return None;
        }
        if let Some(r) = touch_key(st, &key) {
            return Some((self.slot_ref(&r), false));
        }
        let Some(total) = entry_total_bytes(entry) else {
            st.rejected += 1;
            return None;
        };
        let Some(class) = self.class_for(total) else {
            st.rejected += 1;
            return None;
        };
        // Receiving a spill must not evict another chunk to make room for it.
        let destination = if incoming {
            self.reclaim_expired(st, Instant::now());
            if self.utilization_ratio_locked(st) >= self.high_watermark {
                return None;
            }
            self.take_free_slot(st, class)
        } else {
            self.allocate(st, class)
        };
        let Some((slab_id, slot)) = destination else {
            st.rejected += 1;
            return None;
        };
        let offset = self.slot_offset(slab_id, class, slot);
        // SAFETY: the slot is owned by this call (taken from a free list or an expired
        // quarantine under the lock), and `offset + total` lies inside the region.
        let dst = unsafe { std::slice::from_raw_parts_mut(self.base.add(offset as usize), total) };
        encode_slot(dst, &key, entry);

        st.clock += 1;
        let last_access = st.clock;
        let generation = st.inserts + 1;
        let slot_bytes = SLOT_CLASSES[class] as u64;
        let slab = st.slabs[slab_id as usize]
            .as_mut()
            .expect("allocated slab must exist");
        slab.live += 1;
        slab.slot_keys[slot as usize] = Some(key);
        st.classes[class].lru.insert((last_access, key));
        st.global_lru.insert((last_access, key));
        let resident = Resident {
            class,
            slab: slab_id,
            slot,
            len: total as u32,
            generation,
            last_access,
            holds: 0,
        };
        st.index.insert(key, resident);
        st.used_bytes += total as u64;
        st.live_slot_bytes += slot_bytes;
        st.inserts += 1;
        let slot_ref = self.slot_ref(&resident);

        if let Some(journal) = st.journal.as_mut() {
            journal.record(ChunkMutation::Publish(key, slot_ref));
        }
        if !incoming {
            self.pre_evict(st, class, key);
        }
        Some((slot_ref, true))
    }

    /// Refreshes recency for a resident chunk without decoding or inserting.
    pub fn touch(&self, key: &ChunkKey) -> Option<SlotRef> {
        let mut st = self.state.lock();
        touch_key(&mut st, key).map(|r| self.slot_ref(&r))
    }

    /// Reads a resident chunk, refreshing its recency. Copies raw slot bytes under the lock
    /// and performs checksum verification and decoding after releasing it.
    pub fn get_entry(&self, key: &ChunkKey) -> Option<Arc<ChunkEntry>> {
        self.read_entry(key, None).map(Arc::new)
    }

    pub(crate) fn read_entry(&self, key: &ChunkKey, generation: Option<u64>) -> Option<ChunkEntry> {
        let raw = {
            let mut st = self.state.lock();
            if generation.is_some_and(|g| st.index.get(key).is_none_or(|r| r.generation != g)) {
                return None;
            }
            let Some(r) = touch_key(&mut st, key) else {
                st.misses += 1;
                return None;
            };
            st.hits += 1;
            if st.touched.len() < TOUCH_CAP {
                st.touched.push(*key);
            }
            let offset = self.slot_offset(r.slab, r.class, r.slot);
            // SAFETY: the slot is resident and the lock is held, so nothing reuses it meanwhile.
            let src = unsafe {
                std::slice::from_raw_parts(self.base.add(offset as usize), r.len as usize)
            };
            src.to_vec()
        };
        let (stored, entry) = decode_slot(&raw)?;
        (stored == *key).then_some(entry)
    }

    /// Where a resident chunk lives, without touching its recency.
    pub fn locate(&self, key: &ChunkKey) -> Option<SlotRef> {
        let st = self.state.lock();
        st.index.get(key).map(|r| self.slot_ref(r))
    }

    /// Drops a resident chunk on request from the directory. Its slot is quarantined.
    pub fn remove(&self, key: &ChunkKey) -> bool {
        let mut st = self.state.lock();
        self.evict_key(&mut st, *key, false)
    }

    /// Keys evicted by local pressure since the last call.
    pub fn drain_evicted(&self) -> Vec<ChunkKey> {
        std::mem::take(&mut self.state.lock().evicted)
    }

    /// Keys hit since the last call, in hit order, possibly with repeats.
    pub fn drain_touched(&self) -> Vec<ChunkKey> {
        std::mem::take(&mut self.state.lock().touched)
    }

    pub fn stats(&self) -> ArenaStats {
        let mut st = self.state.lock();
        self.reclaim_expired(&mut st, Instant::now());
        ArenaStats {
            hits: st.hits,
            misses: st.misses,
            inserts: st.inserts,
            evictions: st.evictions,
            rejected: st.rejected,
            entries: st.index.len(),
            used_bytes: st.used_bytes,
            capacity_bytes: self.capacity_bytes,
            free_bytes: self.free_bytes_locked(&st),
        }
    }

    fn class_for(&self, total: usize) -> Option<usize> {
        SLOT_CLASSES
            .iter()
            .position(|&slot_bytes| slot_bytes <= self.slab_bytes && slot_bytes >= total)
    }

    fn slot_offset(&self, slab: u32, class: usize, slot: u32) -> u64 {
        u64::from(slab) * self.slab_bytes as u64 + u64::from(slot) * SLOT_CLASSES[class] as u64
    }

    fn slot_ref(&self, r: &Resident) -> SlotRef {
        SlotRef {
            offset: self.slot_offset(r.slab, r.class, r.slot),
            len: r.len,
            generation: r.generation,
        }
    }

    fn free_bytes_locked(&self, st: &State) -> u64 {
        let free = self
            .capacity_bytes
            .saturating_sub(st.live_slot_bytes + st.quarantined_slot_bytes);
        debug_assert_eq!(
            free,
            (st.free_slabs.len() as u64) * self.slab_bytes as u64
                + st.slabs
                    .iter()
                    .flatten()
                    .map(|slab| (slab.free.len() as u64) * SLOT_CLASSES[slab.class] as u64)
                    .sum::<u64>()
        );
        free
    }

    fn utilization_ratio_locked(&self, st: &State) -> f64 {
        let occupied = self
            .capacity_bytes
            .saturating_sub(self.free_bytes_locked(st));
        occupied as f64 / self.capacity_bytes as f64
    }

    /// Reclaims all quarantined slots whose grace period has elapsed, returning completely idle
    /// slabs back to the shared free-slab pool.
    fn reclaim_expired(&self, st: &mut State, now: Instant) {
        while let Some(&(since, slab_id, slot_idx)) = st.quarantine.front() {
            if now.duration_since(since) < self.quarantine {
                break;
            }
            st.quarantine.pop_front();
            let Some(slab) = st.slabs[slab_id as usize].as_mut() else {
                continue;
            };
            let class = slab.class;
            let slot_bytes = SLOT_CLASSES[class] as u64;
            let state = &mut st.classes[class];
            state.quarantined -= 1;
            if !slab.free.is_empty() {
                state.forget_free((slab.free.len(), slab_id));
            }
            slab.quarantined -= 1;
            st.quarantined_slot_bytes -= slot_bytes;
            slab.free.push(slot_idx);
            if slab.live == 0 && slab.quarantined == 0 {
                debug_assert_eq!(slab.free.len() as u32, slab.total_slots);
                state.total_slots -= slab.total_slots as usize;
                st.slabs[slab_id as usize] = None;
                st.free_slabs.push(slab_id);
            } else {
                state.track_free((slab.free.len(), slab_id));
            }
        }
    }

    fn evict_key(&self, st: &mut State, key: ChunkKey, record_eviction: bool) -> bool {
        if st.index.get(&key).is_some_and(|r| r.holds > 0) {
            return false;
        }
        let Some(r) = st.index.remove(&key) else {
            return false;
        };
        st.classes[r.class].lru.remove(&(r.last_access, key));
        st.global_lru.remove(&(r.last_access, key));
        let slab = st.slabs[r.slab as usize]
            .as_mut()
            .expect("resident slab must exist");
        slab.slot_keys[r.slot as usize] = None;
        slab.live -= 1;
        slab.quarantined += 1;
        st.classes[r.class].quarantined += 1;
        let slot_bytes = SLOT_CLASSES[r.class] as u64;
        st.used_bytes -= u64::from(r.len);
        st.live_slot_bytes -= slot_bytes;
        st.quarantined_slot_bytes += slot_bytes;
        if !st.readers.contains_key(&(r.slab, r.slot)) {
            st.quarantine.push_back((Instant::now(), r.slab, r.slot));
        }
        if let Some(journal) = st.journal.as_mut() {
            journal.record(ChunkMutation::Evict(key, self.slot_ref(&r)));
        }
        if record_eviction {
            if st.journal.is_none() && st.evicted.len() < REPORT_CAP {
                st.evicted.push(key);
            }
            st.evictions += 1;
        }
        true
    }

    fn take_free_slot(&self, st: &mut State, class: usize) -> Option<(u32, u32)> {
        let state = &mut st.classes[class];
        let slab_id = if let Some((_, id)) = state.active {
            id
        } else {
            let id = st.free_slabs.pop()?;
            let slab = Slab::new(class, self.slab_bytes);
            state.total_slots += slab.total_slots as usize;
            st.slabs[id as usize] = Some(slab);
            id
        };
        let slab = st.slabs[slab_id as usize]
            .as_mut()
            .expect("selected slab exists");
        let slot = slab.free.pop().expect("selected slab has free slot");
        state.active = if slab.free.is_empty() {
            state.available.pop_first()
        } else {
            Some((slab.free.len(), slab_id))
        };
        Some((slab_id, slot))
    }

    /// Takes a free slot of `class`, reclaiming expired quarantine slots or assigning an idle
    /// slab from the shared pool as needed. When no slot can be made available immediately,
    /// moves the coldest candidate(s) into quarantine; if `quarantine` is zero, the evicted
    /// slot or slab is reclaimed and returned right away.
    fn allocate(&self, st: &mut State, class: usize) -> Option<(u32, u32)> {
        if !st.quarantine.is_empty() {
            self.reclaim_expired(st, Instant::now());
        }

        if let Some(slot) = self.take_free_slot(st, class) {
            return Some(slot);
        }

        // No free slot in `class` and no unassigned slabs: evict into quarantine.
        if let Some(&(_, victim_key)) = st.classes[class].lru.first() {
            self.evict_key(st, victim_key, true);
            if self.quarantine.is_zero() {
                self.reclaim_expired(st, Instant::now());
                return self.take_free_slot(st, class);
            }
            return None;
        }

        // This class owns no resident entries at all, so reclaiming a whole slab from another
        // class is required. Avoid draining additional slabs if one is already waiting solely
        // on quarantine expiration.
        let already_draining = st
            .slabs
            .iter()
            .flatten()
            .any(|slab| slab.live == 0 && slab.quarantined > 0);
        if !already_draining
            && let Some(&(_, coldest_key)) = st.global_lru.first()
            && let Some(&coldest) = st.index.get(&coldest_key)
            && st.slabs[coldest.slab as usize]
                .as_ref()
                .is_some_and(|slab| slab.pinned == 0)
        {
            let victim_slab = coldest.slab;
            let keys: Vec<ChunkKey> = st.slabs[victim_slab as usize]
                .as_ref()
                .map(|slab| slab.slot_keys.iter().copied().flatten().collect())
                .unwrap_or_default();
            for key in keys {
                self.evict_key(st, key, true);
            }
            if self.quarantine.is_zero() {
                self.reclaim_expired(st, Instant::now());
                return self.take_free_slot(st, class);
            }
        }
        None
    }

    /// Proactively moves the oldest resident entries into quarantine once live occupancy crosses
    /// `high_watermark`, keeping fresh free slots cycling in as quarantine expires.
    fn pre_evict(&self, st: &mut State, class: usize, protect: ChunkKey) {
        if self.high_watermark >= 1.0 {
            return;
        }
        let max_live_bytes = (self.capacity_bytes as f64 * self.high_watermark).floor() as u64;
        for _ in 0..PRE_EVICT_BATCH {
            if st.live_slot_bytes <= max_live_bytes || st.index.len() <= 1 {
                break;
            }
            let Some(victim) = st
                .global_lru
                .iter()
                .find_map(|&(_, key)| (key != protect).then_some(key))
            else {
                break;
            };
            self.evict_key(st, victim, true);
        }

        // If the active class just consumed its last free slot and no free slabs remain, ensure
        // at least one slot of that class is aging in quarantine.
        if st.free_slabs.is_empty()
            && st.classes[class].lru.len() > 1
            && st.classes[class].active.is_none()
            && st.classes[class].quarantined == 0
            && let Some(victim) = st.classes[class]
                .lru
                .iter()
                .find_map(|&(_, key)| (key != protect).then_some(key))
        {
            self.evict_key(st, victim, true);
        }
    }
}

impl ChunkStore for ArenaStore {
    fn get(&self, keys: &[ChunkKey], out: &mut Vec<Option<Arc<ChunkEntry>>>) {
        out.extend(keys.iter().map(|key| self.get_entry(key)));
    }

    fn put(&self, entries: &[(ChunkKey, Arc<ChunkEntry>)]) {
        for (key, entry) in entries {
            self.put_entry(*key, entry);
        }
    }
}

fn choose_slab_bytes(budget_bytes: u64) -> usize {
    SLOT_CLASSES
        .iter()
        .copied()
        .rev()
        .find(|&s| (s as u64).saturating_mul(SLOT_CLASSES.len() as u64) <= budget_bytes)
        .unwrap_or(SLOT_CLASSES[0])
}

pub(crate) fn entry_total_bytes(entry: &ChunkEntry) -> Option<usize> {
    let words = entry.ids.len().checked_add(entry.media.len())?;
    HEADER_BYTES
        .checked_add(words.checked_mul(4)?)?
        .checked_add(TRAILER_BYTES)
}

fn valid_media(media: &[u32], ids: usize) -> bool {
    media.is_sorted() && media.last().is_none_or(|&idx| idx as usize <= ids)
}

fn slot_checksum(body: &[u8]) -> u64 {
    let hash = blake3::hash(body);
    u64::from_le_bytes(
        hash.as_bytes()[..TRAILER_BYTES]
            .try_into()
            .expect("8-byte checksum slice"),
    )
}

/// Moves a resident chunk to the most recent generation.
fn touch_key(st: &mut State, key: &ChunkKey) -> Option<Resident> {
    st.clock += 1;
    let generation = st.clock;
    let r = st.index.get_mut(key)?;
    if r.holds > 0 {
        r.last_access = generation;
        return Some(*r);
    }
    st.classes[r.class].lru.remove(&(r.last_access, *key));
    st.classes[r.class].lru.insert((generation, *key));
    st.global_lru.remove(&(r.last_access, *key));
    st.global_lru.insert((generation, *key));
    r.last_access = generation;
    Some(*r)
}

fn class_code(class: ChunkClass) -> u8 {
    match class {
        ChunkClass::Shared => 0,
        ChunkClass::Session => 1,
        ChunkClass::Volatile => 2,
    }
}

fn encode_slot(dst: &mut [u8], key: &ChunkKey, entry: &ChunkEntry) {
    dst[0..16].copy_from_slice(key);
    dst[16..20].copy_from_slice(&(entry.ids.len() as u32).to_le_bytes());
    dst[20..24].copy_from_slice(&(entry.media.len() as u32).to_le_bytes());
    dst[24..32].copy_from_slice(&(entry.bytes as u64).to_le_bytes());
    dst[32] = class_code(entry.class);
    dst[33..HEADER_BYTES].fill(0);
    let (body, trailer) = dst.split_at_mut(dst.len() - TRAILER_BYTES);
    let (ids, media) = body[HEADER_BYTES..].split_at_mut(entry.ids.len() * 4);
    for (out, words) in [(ids, &entry.ids), (media, &entry.media)] {
        for (bytes, word) in out.chunks_exact_mut(4).zip(words.iter()) {
            bytes.copy_from_slice(&word.to_le_bytes());
        }
    }
    trailer.copy_from_slice(&slot_checksum(body).to_le_bytes());
}

/// Decodes a slot image. The image may come from a peer, so every length and the trailing
/// 64-bit checksum are verified before allocating token arrays.
pub(crate) fn decode_slot(bytes: &[u8]) -> Option<(ChunkKey, ChunkEntry)> {
    if bytes.len() < HEADER_BYTES + TRAILER_BYTES {
        return None;
    }
    let key: ChunkKey = bytes[0..16].try_into().ok()?;
    let ids_len = u32::from_le_bytes(bytes[16..20].try_into().ok()?) as usize;
    let media_len = u32::from_le_bytes(bytes[20..24].try_into().ok()?) as usize;
    let chunk_bytes = u64::from_le_bytes(bytes[24..32].try_into().ok()?) as usize;
    let class = match bytes[32] {
        0 => ChunkClass::Shared,
        1 => ChunkClass::Session,
        2 => ChunkClass::Volatile,
        _ => return None,
    };
    let body_end =
        HEADER_BYTES.checked_add(4usize.checked_mul(ids_len.checked_add(media_len)?)?)?;
    let total = body_end.checked_add(TRAILER_BYTES)?;
    if bytes.len() < total {
        return None;
    }
    let expected = u64::from_le_bytes(bytes[body_end..total].try_into().ok()?);
    if slot_checksum(&bytes[..body_end]) != expected {
        return None;
    }
    let words = |from: usize, count: usize| -> Arc<[u32]> {
        bytes[from..from + 4 * count]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().expect("chunk of four bytes")))
            .collect()
    };
    let ids = words(HEADER_BYTES, ids_len);
    let media = words(HEADER_BYTES + 4 * ids_len, media_len);
    Some((
        key,
        ChunkEntry {
            ids,
            media,
            class,
            bytes: chunk_bytes,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(n: u32) -> ChunkKey {
        let mut key = [0u8; 16];
        key[..4].copy_from_slice(&n.to_le_bytes());
        key
    }

    fn entry(ids: &[u32], media: &[u32]) -> ChunkEntry {
        ChunkEntry {
            ids: ids.into(),
            media: media.into(),
            class: ChunkClass::Session,
            bytes: 77,
        }
    }

    fn fabric() -> Arc<Fabric> {
        Fabric::new(keel_transport::FabricConfig::default()).unwrap()
    }

    #[test]
    fn round_trips_payload_and_key() {
        let f = fabric();
        let arena = ArenaStore::new_default(&f, 8 << 20).unwrap();
        let e = entry(&[1, 2, 3], &[9]);
        let at = arena.put_entry(key(1), &e).unwrap();
        assert_eq!(at.len as usize, HEADER_BYTES + 16 + TRAILER_BYTES);
        let back = arena.get_entry(&key(1)).unwrap();
        assert_eq!(&*back.ids, &[1, 2, 3]);
        assert_eq!(&*back.media, &[9]);
        assert_eq!(back.bytes, 77);
        assert_eq!(back.class, ChunkClass::Session);
        assert_eq!(arena.locate(&key(1)), Some(at));
        assert_eq!(arena.used_bytes(), at.len as u64);
        assert_eq!(
            arena.free_bytes(),
            arena.capacity_bytes() - SLOT_CLASSES[0] as u64
        );
    }

    #[test]
    fn slot_image_is_self_describing() {
        let e = entry(&[4, 5], &[]);
        let mut buf = vec![0u8; HEADER_BYTES + 8 + TRAILER_BYTES];
        encode_slot(&mut buf, &key(7), &e);
        let (k, back) = decode_slot(&buf).unwrap();
        assert_eq!(k, key(7));
        assert_eq!(&*back.ids, &[4, 5]);
        assert!(decode_slot(&buf[..HEADER_BYTES + 8]).is_none());
        assert!(decode_slot(&buf[..HEADER_BYTES + 4]).is_none());
    }

    #[test]
    fn slot_checksum_rejects_corrupted_and_torn_reads() {
        let e1 = entry(&[10, 20, 30, 40], &[7]);
        let e2 = entry(&[99, 88, 77, 66], &[8]);
        let total = entry_total_bytes(&e1).unwrap();
        let mut buf1 = vec![0u8; total];
        let mut buf2 = vec![0u8; total];
        encode_slot(&mut buf1, &key(1), &e1);
        encode_slot(&mut buf2, &key(2), &e2);

        // Single-bit corruption in header, payload, or trailer fails decoding.
        for flip_at in [0, 18, HEADER_BYTES + 4, total - 1] {
            let mut bad = buf1.clone();
            bad[flip_at] ^= 0x01;
            assert!(
                decode_slot(&bad).is_none(),
                "flip at byte {flip_at} must fail checksum"
            );
        }

        // Simulated RDMA torn read: old header (key 1) paired with overwritten payload/trailer from key 2.
        let mut torn = buf1.clone();
        torn[HEADER_BYTES..].copy_from_slice(&buf2[HEADER_BYTES..]);
        assert!(decode_slot(&torn).is_none());

        // Simulated torn read: old key + payload paired with overwritten trailer.
        let mut torn_trailer = buf1.clone();
        torn_trailer[total - TRAILER_BYTES..].copy_from_slice(&buf2[total - TRAILER_BYTES..]);
        assert!(decode_slot(&torn_trailer).is_none());
    }

    #[test]
    fn removed_slot_is_reused_only_after_quarantine() {
        let f = fabric();
        // Exactly one 4 KiB slab (one 4 KiB slot).
        let arena = ArenaStore::new(&f, 4096, Duration::from_millis(50))
            .unwrap()
            .with_high_watermark(1.0);
        arena.put_entry(key(1), &entry(&[1], &[])).unwrap();
        assert_eq!(arena.free_bytes(), 0);
        assert!(arena.remove(&key(1)));
        // Quarantined slot is not yet allocatable.
        assert_eq!(arena.free_bytes(), 0);
        assert!(arena.put_entry(key(2), &entry(&[2], &[])).is_none());
        std::thread::sleep(Duration::from_millis(60));
        assert_eq!(arena.free_bytes(), 4096);
        assert!(arena.put_entry(key(2), &entry(&[2], &[])).is_some());
        assert_eq!(&*arena.get_entry(&key(2)).unwrap().ids, &[2]);
    }

    #[test]
    fn full_class_evicts_least_recently_used_and_reuses_immediately_with_zero_quarantine() {
        let f = fabric();
        let arena = ArenaStore::new(&f, 4096 * 2, Duration::ZERO)
            .unwrap()
            .with_high_watermark(1.0);
        arena.put_entry(key(1), &entry(&[1], &[])).unwrap();
        arena.put_entry(key(2), &entry(&[2], &[])).unwrap();
        arena.get_entry(&key(1)).unwrap();
        assert!(arena.put_entry(key(3), &entry(&[3], &[])).is_some());
        assert_eq!(arena.drain_evicted(), vec![key(2)]);
        assert!(arena.get_entry(&key(1)).is_some());
        assert!(arena.get_entry(&key(2)).is_none());
        assert_eq!(&*arena.get_entry(&key(3)).unwrap().ids, &[3]);
    }

    #[test]
    fn zero_quarantine_reclaims_cross_class_slab_immediately() {
        let f = fabric();
        // 384 KiB -> six 64 KiB slabs.
        let arena = ArenaStore::new(&f, 384 << 10, Duration::ZERO)
            .unwrap()
            .with_high_watermark(1.0);
        let medium: Vec<u32> = vec![42; 2000]; // 16 KiB class, 4 slots/slab -> 24 slots total
        for i in 0..24u32 {
            assert!(arena.put_entry(key(i), &entry(&medium, &[])).is_some());
        }
        let large: Vec<u32> = vec![99; 8000]; // 64 KiB class
        assert!(arena.put_entry(key(100), &entry(&large, &[])).is_some());
        assert_eq!(&*arena.get_entry(&key(100)).unwrap().ids, &large[..]);
        assert_eq!(arena.drain_evicted().len(), 4);
    }

    #[test]
    fn put_entry_checked_is_atomic_for_insert_vs_refresh() {
        let f = fabric();
        let arena = ArenaStore::new_default(&f, 8 << 20).unwrap();
        let (slot1, newly1) = arena
            .put_entry_checked(key(1), &entry(&[1, 2], &[]))
            .unwrap();
        assert!(newly1);
        let (slot2, newly2) = arena
            .put_entry_checked(key(1), &entry(&[1, 2], &[]))
            .unwrap();
        assert!(!newly2);
        assert_eq!(slot1, slot2);
    }

    #[test]
    fn single_hot_class_exceeds_one_sixth_budget_and_reclaims_slabs() {
        let f = fabric();
        // 384 KiB -> six 64 KiB slabs (supports 4 KiB, 16 KiB, and 64 KiB classes).
        let budget = 384 << 10;
        let arena = ArenaStore::new(&f, budget, Duration::from_millis(120))
            .unwrap()
            .with_high_watermark(1.0);
        assert_eq!(arena.slab_bytes(), 64 << 10);
        assert_eq!(arena.capacity_bytes(), budget);

        // A 16 KiB class entry (~2000 u32s = 8040 bytes -> 16 KiB slot).
        // Each 64 KiB slab holds 4 slots, so all 6 slabs hold 24 slots (100% of arena).
        let medium: Vec<u32> = vec![42; 2000];
        for i in 0..24u32 {
            assert!(
                arena.put_entry(key(i), &entry(&medium, &[])).is_some(),
                "slot {i} should fit in elastic slabs"
            );
        }
        assert_eq!(arena.free_bytes(), 0);
        assert!(arena.is_above_high_watermark());

        // Drop all 16 KiB entries; slabs stay quarantined until the grace period expires.
        for i in 0..24u32 {
            assert!(arena.remove(&key(i)));
        }
        let large: Vec<u32> = vec![99; 8000]; // ~32 KiB -> 64 KiB slot
        assert!(arena.put_entry(key(100), &entry(&large, &[])).is_none());

        std::thread::sleep(Duration::from_millis(140));
        assert_eq!(arena.free_bytes(), budget);

        // Returned slabs are now reusable by the 64 KiB class.
        for i in 100..106u32 {
            assert!(arena.put_entry(key(i), &entry(&large, &[])).is_some());
        }
        assert_eq!(arena.free_bytes(), 0);
    }

    #[test]
    fn high_watermark_pre_evicts_and_avoids_write_stalls() {
        let f = fabric();
        // 10 slabs of 4 KiB = 40 KiB (10 slots).
        let arena = ArenaStore::new(&f, 4096 * 10, Duration::from_millis(20))
            .unwrap()
            .with_high_watermark(0.70);
        // Fill 8 slots (> 70% watermark): pre-eviction moves the oldest entry into quarantine.
        for i in 0..8u32 {
            assert!(arena.put_entry(key(i), &entry(&[i], &[])).is_some());
        }
        let evicted = arena.drain_evicted();
        assert!(!evicted.is_empty());
        assert_eq!(evicted[0], key(0));

        // Wait for the pre-evicted quarantine slot(s) to expire, then continue inserting
        // without hitting a single rejection.
        std::thread::sleep(Duration::from_millis(30));
        for i in 8..11u32 {
            assert!(arena.put_entry(key(i), &entry(&[i], &[])).is_some());
        }
        assert_eq!(arena.stats().rejected, 0);
    }

    #[test]
    fn partial_slab_reclaim_packs_the_fullest_slab_and_releases_idle_slabs() {
        let f = fabric();
        let arena = ArenaStore::new(&f, 384 << 10, Duration::ZERO)
            .unwrap()
            .with_high_watermark(1.0);
        let e = entry(&vec![1; 2000], &[]);
        let slots: Vec<_> = (0..8)
            .map(|i| arena.put_entry(key(i), &e).unwrap())
            .collect();
        // Two 64 KiB slabs with four slots each. Free two in the first and one in the second.
        for i in [0, 1, 4] {
            assert!(arena.remove(&key(i)));
        }
        let reused = arena.put_entry(key(8), &e).unwrap();
        assert_eq!(reused.offset, slots[4].offset);
        assert_ne!(reused.generation, slots[4].generation);
        for i in [2, 3] {
            assert!(arena.remove(&key(i)));
        }
        assert_eq!(arena.free_bytes(), arena.capacity_bytes() - (64 << 10));
        let large = entry(&vec![2; 8000], &[]);
        assert_eq!(
            arena.put_entry(key(9), &large).unwrap().offset,
            slots[0].offset
        );
        assert!(arena.put_entry(key(10), &e).is_some());
        assert_eq!(arena.get_entry(&key(9)).unwrap().ids, large.ids);
    }

    #[test]
    fn oversized_chunks_are_rejected() {
        let f = fabric();
        let arena = ArenaStore::new_default(&f, 8 << 20).unwrap();
        let big: Vec<u32> = vec![0; (4 << 20) / 4];
        assert!(arena.put_entry(key(1), &entry(&big, &[])).is_none());
        assert_eq!(arena.stats().rejected, 1);
    }
}
