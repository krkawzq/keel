//! Media prefetch component.
//!
//! Owns the `MediaInput` ring that Master fills with preprocessed RGB8 pixels and that the
//! slave reads through `PrefetchMedia`. Each step may prefetch pixels still needed by an
//! active or queued request and evict embeddings nothing references any more. A slot range is
//! busy from submission until the step that reads it completes.

use std::any::Any;
use std::collections::{HashMap, HashSet, VecDeque};
use std::time::{Duration, Instant};

use crate::planning::{BufferPurpose, Completion, SlotOp, Ticket};

use crate::component::{
    AuxBufferHandle, CompletionCx, ComponentError, ComponentHost, Gate, OpCx, OpSchedule,
    ReplicaComponent, RoleBinding, RoleBuffers, SeqEnd, SeqFacts, SubmittedStep,
};
use crate::sched::{Phase, SchedView, SeqView};
use crate::{AuxDemand, ExecutionRound, MediaInput, MediaPixels, PlanCheck, RejectReason};

const COMPONENT: &str = "media";
const RANGE_ALIGN: usize = 64;

type MediaId = [u8; 16];
type Range = (usize, usize);

// Do not discard the prefix of an image split by a cut. The next
// chunk still addresses rows relative to the original embedding.
fn cut_items(
    media: &[MediaInput],
    cursor: u64,
    prompt: u64,
) -> Result<Vec<(MediaId, u32)>, RejectReason> {
    let mut unique = std::collections::BTreeMap::new();
    for m in media {
        let (start, end) = m.span;
        if end <= start || u64::from(end) > prompt {
            return Err(RejectReason::Invalid);
        }
        if u64::from(end) > cursor
            && unique
                .insert(m.digest, end - start)
                .is_some_and(|old| old != end - start)
        {
            return Err(RejectReason::Invalid);
        }
    }
    Ok(unique.into_iter().collect())
}

pub(crate) fn cut_media(
    media: &[MediaInput],
    cursor: u64,
    prompt: u64,
) -> Result<Vec<(String, u32)>, RejectReason> {
    use std::fmt::Write;
    let items = cut_items(media, cursor, prompt)?;
    Ok(items
        .into_iter()
        .map(|(digest, rows)| {
            let mut name = String::with_capacity(32);
            for byte in digest {
                write!(&mut name, "{byte:02x}").unwrap();
            }
            (name, rows)
        })
        .collect())
}

impl crate::Replica {
    pub(crate) fn pin_source_cut_media(
        &mut self,
        id: u64,
        media: &[MediaInput],
        cursor: u64,
        prompt: u64,
    ) -> Result<(), RejectReason> {
        let items = cut_items(media, cursor, prompt)?;
        if items.is_empty() {
            return Ok(());
        }
        self.port_mut::<dyn MediaPort>()
            .ok_or(RejectReason::Unsupported)?
            .pin_source(id, &items)
    }

    pub(crate) fn stage_cut_media(
        &mut self,
        id: u64,
        media: &[MediaInput],
        cursor: u64,
        prompt: u64,
    ) -> Result<(), RejectReason> {
        let items = cut_items(media, cursor, prompt)?;
        if items.is_empty() {
            return Ok(());
        }
        self.port_mut::<dyn MediaPort>()
            .ok_or(RejectReason::Unsupported)?
            .stage_import(id, &items)
    }

    pub(crate) fn commit_cut_media(&mut self, id: u64) {
        if let Some(media) = self.port_mut::<dyn MediaPort>() {
            media.commit_import(id);
        }
    }
}

/// Ops and bookkeeping staged by `step_ops` until the batch is submitted or abandoned.
struct StagedOps {
    text_turn: bool,
    vision_batch: bool,
    ranges: Vec<Range>,
    prefetched_ids: Vec<MediaId>,
    evicted_ids: Vec<MediaId>,
}

/// Budgets for interleaving packed image encoding with text steps.
#[derive(Clone, Copy, Debug)]
pub struct VisionBatchPolicy {
    pub target_images: usize,
    pub max_images: usize,
    pub max_pixels: u64,
    pub max_wait_rounds: u32,
    pub max_wait_time: Duration,
}

impl Default for VisionBatchPolicy {
    fn default() -> Self {
        Self {
            target_images: 4,
            max_images: 16,
            max_pixels: 16 << 20,
            max_wait_rounds: 2,
            max_wait_time: Duration::from_millis(5),
        }
    }
}

type EmbeddingBytes = Box<dyn Fn(&MediaPixels) -> Option<u64> + Send + Sync>;

struct EmbeddingBudget {
    capacity: u64,
    charge: EmbeddingBytes,
    bytes_per_token: Option<u64>,
    // Includes pending reservations, so a partially encoded request cannot
    // deadlock waiting for the rest of its images to fit.
    costs: HashMap<MediaId, u64>,
    idle: VecDeque<MediaId>,
}

impl EmbeddingBudget {
    fn reserve(&mut self, pixels: &[MediaPixels]) -> Result<bool, &'static str> {
        let mut incoming = HashMap::new();
        for p in pixels {
            let bytes = (self.charge)(p)
                .filter(|&n| n > 0)
                .ok_or("invalid embedding size")?;
            if self
                .costs
                .get(&p.media_id)
                .is_some_and(|&expected| bytes != expected)
            {
                return Err("embedding geometry mismatch");
            }
            if incoming
                .insert(p.media_id, bytes)
                .is_some_and(|old| old != bytes)
            {
                return Err("embedding geometry mismatch");
            }
        }
        let mut remaining = incoming.values().try_fold(self.capacity, |left, bytes| {
            left.checked_sub(*bytes)
                .ok_or("vision request exceeds embedding capacity")
        })?;
        let idle: HashSet<_> = self.idle.iter().copied().collect();
        for (id, &bytes) in self
            .costs
            .iter()
            .filter(|(id, _)| !incoming.contains_key(*id))
        {
            if !idle.contains(id) {
                let Some(left) = remaining.checked_sub(bytes) else {
                    return Ok(false);
                };
                remaining = left;
            }
        }
        self.idle.retain(|id| !incoming.contains_key(id));
        self.costs.extend(incoming);
        Ok(true)
    }

    fn evictions(
        &mut self,
        needed: &HashSet<MediaId>,
        resident: &HashSet<MediaId>,
    ) -> Vec<MediaId> {
        self.costs
            .retain(|id, _| resident.contains(id) || needed.contains(id));
        self.idle
            .retain(|id| resident.contains(id) && !needed.contains(id));
        for &id in resident {
            if !needed.contains(&id) && !self.idle.contains(&id) {
                self.idle.push_back(id);
            }
        }
        let mut used = self.costs.values().copied().fold(0u64, u64::saturating_add);
        let mut evict = Vec::new();
        for id in &self.idle {
            if used <= self.capacity && self.costs.contains_key(id) {
                continue;
            }
            used = used.saturating_sub(self.costs.get(id).copied().unwrap_or(0));
            evict.push(*id);
        }
        evict
    }
}

struct MediaFlight {
    ticket: Ticket,
    ranges: Vec<Range>,
    ids: Vec<MediaId>,
}

/// Host interface for a pre-admission raster encoder. Alternative implementations
/// supply this port to participate in reservations, overlap, cancellation and tuning.
pub trait MediaPort {
    /// Keep the source resident while a frozen sequence is absent from scheduler views.
    fn pin_source(&mut self, _req: u64, _items: &[([u8; 16], u32)]) -> Result<(), RejectReason> {
        Err(RejectReason::Unsupported)
    }
    /// Validate a destination before its synchronous inactive import. Sequence
    /// retirement cancels a staged import that did not receive an engine receipt.
    fn stage_import(&mut self, _req: u64, _items: &[([u8; 16], u32)]) -> Result<(), RejectReason> {
        Err(RejectReason::Unsupported)
    }
    /// Publish only after all engine ranks have accepted the imported rows.
    fn commit_import(&mut self, _req: u64) {}

    fn reserve_cached(&mut self, req: u64, ids: Vec<[u8; 16]>) -> bool;
    fn try_reserve(
        &mut self,
        req: u64,
        pixels: &mut Vec<MediaPixels>,
    ) -> Result<bool, &'static str>;
    fn submitted(&self, req: u64) -> bool;
    fn ready(&self, req: u64) -> Result<bool, &'static str>;
    fn release(&mut self, req: u64);
    fn register(&mut self, pixels: MediaPixels);
    fn batch_policy(&self) -> VisionBatchPolicy;
    fn set_batch_policy(&mut self, policy: VisionBatchPolicy);
}

pub struct MediaComponent {
    plan_check: Option<PlanCheck>,
    cache: Option<EmbeddingBudget>,
    policy: VisionBatchPolicy,
    round: Option<ExecutionRound>,
    reservations: VecDeque<(u64, Vec<MediaId>, Instant)>,
    failed: HashSet<MediaId>,
    cut_pins: HashMap<u64, Vec<MediaId>>,
    cut_imports: HashMap<u64, Vec<(MediaId, u64)>>,
    waited_rounds: u32,
    text_due: bool,
    byte_len: Option<usize>,
    handle: Option<AuxBufferHandle>,
    buf_id: Option<crate::planning::BufferId>,
    write_cursor: usize,
    /// Preprocessed RGB8 pixels waiting to be copied into the ring and prefetched.
    pending_pixels: HashMap<MediaId, MediaPixels>,
    /// Media IDs currently prefetched into the Prefill Engine's bounded cache.
    prefetched: HashSet<MediaId>,
    /// Byte ranges referenced by batches the slave has not completed yet.
    in_flight_ranges: Vec<Range>,
    flights: VecDeque<MediaFlight>,
    staged: Option<StagedOps>,
    /// Digests whose payload cannot fit the ring, collected by the last `step_ops`.
    oversized: HashSet<MediaId>,
}

impl MediaComponent {
    /// `byte_len` is the ring size; it is clamped to at least 64 KiB and rounded up to a page.
    pub fn new(byte_len: usize) -> Self {
        let byte_len = byte_len
            .max(65536)
            .checked_next_multiple_of(4096)
            .filter(|&n| n <= isize::MAX as usize);
        Self {
            plan_check: None,
            cache: None,
            policy: VisionBatchPolicy::default(),
            round: None,
            reservations: VecDeque::new(),
            failed: HashSet::new(),
            cut_pins: HashMap::new(),
            cut_imports: HashMap::new(),
            waited_rounds: 0,
            text_due: false,
            byte_len,
            handle: None,
            buf_id: None,
            write_cursor: 0,
            pending_pixels: HashMap::new(),
            prefetched: HashSet::new(),
            in_flight_ranges: Vec::new(),
            flights: VecDeque::new(),
            staged: None,
            oversized: HashSet::new(),
        }
    }

    /// Enable cross-request reuse only when the model knows the slave's
    /// exact storage format and budget, before accepting any work.
    pub fn enable_reuse(
        &mut self,
        capacity: u64,
        charge: impl Fn(&MediaPixels) -> Option<u64> + Send + Sync + 'static,
    ) {
        self.cache = Some(EmbeddingBudget {
            capacity,
            charge: Box::new(charge),
            bytes_per_token: None,
            costs: HashMap::new(),
            idle: VecDeque::new(),
        });
    }

    /// Advertise a token budget only when prompt spans count fixed-size embedding rows.
    pub fn enable_token_reuse(
        &mut self,
        capacity: u64,
        bytes_per_token: u64,
        rows: impl Fn(&MediaPixels) -> u64 + Send + Sync + 'static,
    ) {
        self.enable_reuse(capacity, move |p| rows(p).checked_mul(bytes_per_token));
        self.cache.as_mut().unwrap().bytes_per_token = Some(bytes_per_token);
    }

    /// On a full hit pin all images atomically, bypassing even CPU raster decode.
    pub fn reserve_cached(&mut self, req: u64, ids: Vec<MediaId>) -> bool {
        let Some(cache) = &mut self.cache else {
            return false;
        };
        if ids.is_empty()
            || self.reservations.iter().any(|r| r.0 == req)
            || ids.iter().any(|id| {
                !cache.costs.contains_key(id)
                    || !self.prefetched.contains(id)
                    || self.flights.iter().any(|f| f.ids.contains(id))
            })
        {
            return false;
        }
        cache.idle.retain(|id| !ids.contains(id));
        self.reservations.push_back((req, ids, Instant::now()));
        true
    }

    pub fn batch_policy(&self) -> VisionBatchPolicy {
        self.policy
    }

    pub fn set_batch_policy(&mut self, policy: VisionBatchPolicy) {
        self.policy = policy;
    }

    pub fn with_batch_policy(mut self, policy: VisionBatchPolicy) -> Self {
        self.policy = policy;
        self
    }

    pub fn set_plan_check(&mut self, check: PlanCheck) {
        self.plan_check = Some(check);
    }

    pub(crate) fn has_waiting_batch(&self) -> bool {
        !self.reservations.is_empty() && !self.pending_pixels.is_empty() && self.flights.is_empty()
    }

    /// True if `digest` is resident in the slave's vision cache and no longer in flight.
    pub(crate) fn is_media_ready(&self, digest: &MediaId) -> bool {
        self.prefetched.contains(digest) && !self.flights.iter().any(|f| f.ids.contains(digest))
    }

    pub(crate) fn schedule(
        &mut self,
        policy: &mut dyn crate::BatchPolicy,
        text_ready: usize,
        decode_ready: usize,
        tpot_us: u32,
    ) {
        // A backlog of expired image deadlines must leave one text
        // opportunity after each accepted encoder ticket.
        if self.text_due && text_ready > 0 {
            self.round = Some(ExecutionRound::Text);
            return;
        }
        let mut seen = HashSet::new();
        let mut pixels = 0u64;
        let mut grid_cells = 0u64;
        for (_, ids, _) in &self.reservations {
            for id in ids {
                if let Some(p) = self.pending_pixels.get(id)
                    && seen.insert(id)
                {
                    pixels = pixels.saturating_add(u64::from(p.width) * u64::from(p.height));
                    grid_cells =
                        grid_cells.saturating_add(u64::from(p.grid_h) * u64::from(p.grid_w));
                }
            }
        }
        let demand = AuxDemand {
            component: COMPONENT,
            items: seen.len(),
            cost: pixels,
            output_units: grid_cells,
            text_ready,
            decode_ready,
            tpot_us,
            target_items: self.policy.target_images,
            max_cost: self.policy.max_pixels,
            rounds_waited: self.waited_rounds,
            urgent: self.waited_rounds >= self.policy.max_wait_rounds
                || self.deadline().is_some_and(|t| Instant::now() >= t),
        };
        self.round = Some(match policy.select_round(demand) {
            ExecutionRound::Text if demand.urgent || text_ready == 0 => demand.choose(),
            selected => selected,
        });
    }

    /// Hold embeddings independently of sequence slots while waiting for KV admission.
    pub fn reserve(&mut self, req: u64, mut pixels: Vec<MediaPixels>) -> Result<(), &'static str> {
        if self.try_reserve(req, &mut pixels)? {
            Ok(())
        } else {
            Err("vision embedding budget exhausted")
        }
    }

    fn ring_bytes(&self) -> Result<usize, ComponentError> {
        self.byte_len.ok_or_else(|| ComponentError::Host {
            reason: "media ring exceeds the addressable range".into(),
        })
    }

    // The ring can exceed 4 GiB, but a single PrefetchMedia length is a wire u32.
    fn input_size(len: usize, capacity: usize) -> Option<(u32, usize)> {
        let bytes = u32::try_from(len).ok()?;
        let aligned = len.checked_next_multiple_of(RANGE_ALIGN)?;
        (bytes != 0 && aligned <= capacity).then_some((bytes, aligned))
    }

    /// Keep the decoded rasters with the caller while live embeddings occupy the cache.
    /// Only a successful reservation consumes pixels or changes ownership.
    pub fn try_reserve(
        &mut self,
        req: u64,
        pixels: &mut Vec<MediaPixels>,
    ) -> Result<bool, &'static str> {
        if pixels.is_empty()
            || pixels.iter().any(|p| {
                Self::input_size(p.rgb8.len(), self.ring_len()).is_none()
                    || u64::from(p.width) * u64::from(p.height) > self.policy.max_pixels
            })
        {
            return Err("empty or oversized vision input");
        }
        if self.reservations.iter().any(|r| r.0 == req) {
            return Err("duplicate vision reservation");
        }
        if let Some(cache) = &mut self.cache
            && !cache.reserve(pixels)?
        {
            return Ok(false);
        }
        let mut ids = Vec::new();
        for p in pixels.drain(..) {
            ids.push(p.media_id);
            self.register(p);
        }
        if self.deadline().is_none() {
            self.waited_rounds = 0;
        }
        self.reservations.push_back((req, ids, Instant::now()));
        Ok(true)
    }

    /// Every image is either resident or part of an accepted engine batch.
    pub fn submitted(&self, req: u64) -> bool {
        self.reservations
            .iter()
            .find(|r| r.0 == req)
            .is_some_and(|r| r.1.iter().all(|id| self.prefetched.contains(id)))
    }

    pub(crate) fn flight_ids(&self, ticket: Ticket) -> Option<&[MediaId]> {
        self.flights
            .iter()
            .find(|f| f.ticket == ticket)
            .map(|f| f.ids.as_slice())
    }

    pub fn ready(&self, req: u64) -> Result<bool, &'static str> {
        let (_, ids, _) = self
            .reservations
            .iter()
            .find(|r| r.0 == req)
            .ok_or("unknown vision reservation")?;
        if ids.iter().any(|id| self.failed.contains(id)) {
            return Err("vision encoding failed");
        }
        Ok(ids.iter().all(|id| {
            self.prefetched.contains(id) && !self.flights.iter().any(|f| f.ids.contains(id))
        }))
    }

    pub fn release(&mut self, req: u64) {
        if let Some(pos) = self.reservations.iter().position(|r| r.0 == req)
            && let Some((_, ids, _)) = self.reservations.remove(pos)
        {
            for id in ids {
                if !self.reservations.iter().any(|r| r.1.contains(&id)) {
                    self.failed.remove(&id);
                    self.pending_pixels.remove(&id);
                    if !self.prefetched.contains(&id)
                        && let Some(cache) = &mut self.cache
                    {
                        cache.costs.remove(&id);
                    }
                }
            }
        }
    }

    pub fn deadline(&self) -> Option<Instant> {
        self.reservations
            .iter()
            .find(|r| {
                r.1.iter()
                    .any(|id| !self.prefetched.contains(id) && !self.failed.contains(id))
            })
            .and_then(|r| r.2.checked_add(self.policy.max_wait_time))
    }

    /// Registers pixels for `pixels.media_id`. Pixels for an embedding that is already
    /// prefetched are not needed again.
    pub fn register(&mut self, pixels: MediaPixels) {
        if !self.prefetched.contains(&pixels.media_id) {
            self.pending_pixels.insert(pixels.media_id, pixels);
        }
    }

    /// Returns the ring capacity and the digests that could not be prefetched since the
    /// last call. The replica fails the sequences that reference them.
    pub(crate) fn take_oversized(&mut self) -> Option<(usize, HashSet<MediaId>)> {
        if self.oversized.is_empty() {
            return None;
        }
        let cap = self.handle.as_ref().map_or(0, |h| h.mapping.len());
        Some((cap, std::mem::take(&mut self.oversized)))
    }

    fn ring_len(&self) -> usize {
        self.handle.as_ref().map_or(0, |h| h.mapping.len())
    }

    /// Reserves a `RANGE_ALIGN`-aligned range that overlaps no in-flight read.
    fn alloc_range(&mut self, aligned_len: usize) -> Option<Range> {
        let cap = self.ring_len();
        if aligned_len == 0 || aligned_len > cap {
            return None;
        }
        let cursor = self.write_cursor.min(cap);
        // Pass 1: from write_cursor to the end of the ring.
        if let Some(found) =
            self.find_free_from(cursor, aligned_len, cap, |pos| pos + aligned_len <= cap)
        {
            return Some(found);
        }
        // Pass 2: wrap around, placements starting before write_cursor.
        self.find_free_from(0, aligned_len, cap, |pos| {
            pos < cursor && pos + aligned_len <= cap
        })
    }

    /// Scans candidate placements starting at `pos`, jumping past blocking ranges, while
    /// `in_bounds` holds.
    fn find_free_from(
        &mut self,
        mut pos: usize,
        aligned_len: usize,
        cap: usize,
        in_bounds: impl Fn(usize) -> bool,
    ) -> Option<Range> {
        while in_bounds(pos) {
            let candidate = (pos, pos + aligned_len);
            let mut blocking_end: Option<usize> = None;
            for &r in &self.in_flight_ranges {
                if ranges_overlap(candidate, r) {
                    blocking_end = Some(blocking_end.map_or(r.1, |cur| cur.max(r.1)));
                }
            }
            if let Some(next_pos) = blocking_end {
                let aligned_next = next_pos.next_multiple_of(RANGE_ALIGN);
                if aligned_next <= pos {
                    break;
                }
                pos = aligned_next;
            } else {
                self.write_cursor = if candidate.1 >= cap { 0 } else { candidate.1 };
                self.in_flight_ranges.push(candidate);
                return Some(candidate);
            }
        }
        None
    }

    fn complete_batch(&mut self, comp: &Completion) {
        if let Some(pos) = self.flights.iter().position(|f| f.ticket == comp.ticket)
            && let Some(flight) = self.flights.remove(pos)
        {
            self.release_ranges(&flight.ranges);
            if comp.op_faults.iter().any(|f| f.slot == u32::MAX) {
                for id in flight.ids {
                    self.prefetched.remove(&id);
                    if self.reservations.iter().any(|r| r.1.contains(&id)) {
                        self.failed.insert(id);
                    } else if let Some(cache) = &mut self.cache {
                        // Clean up budget accounting immediately when a cancelled request's
                        // in-flight Vision batch fails so capacity is not leaked until collect_ops.
                        cache.costs.remove(&id);
                        cache.idle.retain(|x| *x != id);
                    }
                }
            }
        }
    }

    fn release_ranges(&mut self, ranges: &[Range]) {
        for r in ranges {
            if let Some(idx) = self.in_flight_ranges.iter().position(|x| x == r) {
                self.in_flight_ranges.swap_remove(idx);
            }
        }
    }

    /// Undoes the ops staged for a batch that did not reach the slave.
    fn rollback_staged(&mut self) {
        if let Some(staged) = self.staged.take() {
            self.release_ranges(&staged.ranges);
            for id in staged.prefetched_ids {
                self.prefetched.remove(&id);
            }
            for id in staged.evicted_ids {
                self.prefetched.insert(id);
            }
        }
    }

    /// Prefetches pixels for media still needed and evicts embeddings nothing needs.
    fn collect_ops(&mut self, seqs: &[SeqFacts<'_>], ops: &mut Vec<SlotOp>) {
        let Some(handle) = self.handle.clone() else {
            return;
        };
        let buf_id = self.buf_id.expect("media buffer id set with handle");

        // Collect every MediaId still needed in deterministic priority order: active
        // Loading/Prefill sequences first (ordered by request id), then queued requests,
        // so queued images cannot fill the ring and starve active sequences.
        let mut needed_set: HashSet<MediaId> = HashSet::new();
        let mut needed_ordered: Vec<MediaId> = Vec::new();
        let mut active_seqs: Vec<&SeqFacts<'_>> = seqs
            .iter()
            .filter(|s| !s.queued && matches!(s.phase, Phase::Loading | Phase::Prefill { .. }))
            .collect();
        active_seqs.sort_by_key(|s| s.req);
        for seq in active_seqs {
            for m in seq.media {
                if u64::from(m.span.1) > seq.committed && needed_set.insert(m.digest) {
                    needed_ordered.push(m.digest);
                }
            }
        }
        for seq in seqs.iter().filter(|s| s.queued) {
            for m in seq.media {
                if needed_set.insert(m.digest) {
                    needed_ordered.push(m.digest);
                }
            }
        }

        if !self.cut_pins.is_empty() {
            // Thaw and activation restore visibility in the ordinary active
            // set. Its current cursor now owns the remaining dependencies.
            for seq in seqs {
                self.cut_pins.remove(&seq.req);
            }
            needed_set.extend(self.cut_pins.values().flatten().copied());
        }

        let mut reserved = HashSet::new();
        let mut waiting = Vec::new();
        for (_, ids, _) in &self.reservations {
            for id in ids {
                needed_set.insert(*id);
                if reserved.insert(*id)
                    && !self.failed.contains(id)
                    && !self.prefetched.contains(id)
                {
                    waiting.push(*id);
                }
            }
        }
        // The same digest can occur in both a reservation and an active
        // sequence. Only the encoder round may emit its dedicated ticket.
        if !reserved.is_empty() {
            needed_ordered.retain(|id| !reserved.contains(id));
        }
        let mut pixel_limit = self.policy.max_pixels;
        let round = self.round.take();
        if self.flights.is_empty() {
            match round {
                Some(ExecutionRound::Text) => (),
                Some(ExecutionRound::Auxiliary {
                    budget: pixel_budget,
                }) => {
                    pixel_limit = pixel_limit.min(pixel_budget);
                    if self.text_due {
                        // If text itself is waiting on unstaged pixels,
                        // give those images first access to the ring.
                        needed_ordered.extend(waiting);
                    } else {
                        waiting.append(&mut needed_ordered);
                        needed_ordered = waiting;
                    }
                }
                None => needed_ordered.extend(waiting),
            }
        }
        // Evict before PrefetchMedia: the slave verifies available space
        // while applying each batch and never evicts a pinned embedding.
        // Even a cancelled request may still have kernels consuming the staging range.
        for f in &self.flights {
            needed_set.extend(f.ids.iter().copied());
        }
        let evicted_ids = if let Some(cache) = &mut self.cache {
            cache.evictions(&needed_set, &self.prefetched)
        } else {
            self.prefetched
                .iter()
                .copied()
                .filter(|id| !needed_set.contains(id))
                .collect()
        };
        for &media_id in &evicted_ids {
            self.prefetched.remove(&media_id);
            self.pending_pixels.remove(&media_id);
            ops.push(SlotOp::EvictMedia { media_id });
        }
        let mut pixels_used = 0u64;
        let mut ranges = Vec::new();
        let mut prefetched_ids = Vec::new();
        let mut oversized_ids = HashSet::new();
        let to_prefetch: Vec<MediaId> = needed_ordered
            .into_iter()
            .filter(|id| !self.prefetched.contains(id) && self.pending_pixels.contains_key(id))
            .collect();
        // An eviction has no input slice. Keep the descriptor and key counts
        // identical by admitting encodes on a subsequent auxiliary ticket.
        for media_id in to_prefetch
            .into_iter()
            .take_while(|_| evicted_ids.is_empty())
        {
            let (len, width, height, grid_h, grid_w) = {
                let Some(pixels) = self.pending_pixels.get(&media_id) else {
                    continue;
                };
                (
                    pixels.rgb8.len(),
                    pixels.width,
                    pixels.height,
                    pixels.grid_h,
                    pixels.grid_w,
                )
            };
            let pixel_count = u64::from(width) * u64::from(height);
            if !prefetched_ids.is_empty()
                && (prefetched_ids.len() >= self.policy.max_images.max(1)
                    || pixels_used.saturating_add(pixel_count) > pixel_limit)
            {
                break;
            }
            let Some((byte_len, aligned_len)) = Self::input_size(len, handle.mapping.len()) else {
                self.pending_pixels.remove(&media_id);
                oversized_ids.insert(media_id);
                continue;
            };
            let Some((offset, end)) = self.alloc_range(aligned_len) else {
                // Defer prefetch to a later step once in-flight reads release space.
                continue;
            };
            let pixels = &self.pending_pixels[&media_id];
            // SAFETY: bounds verified by `alloc_range` against the mapping length.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    pixels.rgb8.as_ptr(),
                    handle.mapping.ptr().as_ptr().add(offset),
                    len,
                );
            }
            ops.push(SlotOp::PrefetchMedia {
                media_id,
                buf_id,
                offset: offset as u64,
                byte_len,
                width,
                height,
                grid_h,
                grid_w,
                flags: if reserved.contains(&media_id) {
                    crate::planning::MEDIA_PREPARE_BATCH
                } else {
                    0
                },
                meta: Vec::new(),
            });
            pixels_used += pixel_count;
            self.prefetched.insert(media_id);
            ranges.push((offset, end));
            prefetched_ids.push(media_id);
        }

        // Ranges and prefetch flags stay in place until the batch is submitted or rolled back.
        self.staged = Some(StagedOps {
            text_turn: round == Some(ExecutionRound::Text),
            vision_batch: prefetched_ids.iter().any(|id| reserved.contains(id)),
            ranges,
            prefetched_ids,
            evicted_ids,
        });
        self.oversized = oversized_ids;
    }
}

fn ranges_overlap(a: Range, b: Range) -> bool {
    a.0 < b.1 && b.0 < a.1
}

impl RoleBinding for MediaComponent {
    fn buffer_ids(&self) -> &[crate::planning::BufferId] {
        self.buf_id.as_slice()
    }

    fn prepare(&mut self, buffers: &mut dyn RoleBuffers) -> Result<(), ComponentError> {
        let (id, handle) =
            buffers.allocate(BufferPurpose::new("media-input"), self.ring_bytes()?)?;
        self.buf_id = Some(id);
        self.handle = Some(handle);
        Ok(())
    }
}

impl MediaPort for MediaComponent {
    fn pin_source(&mut self, req: u64, items: &[(MediaId, u32)]) -> Result<(), RejectReason> {
        if items.iter().any(|(id, _)| !self.is_media_ready(id)) {
            return Err(RejectReason::Busy);
        }
        self.cut_pins
            .insert(req, items.iter().map(|x| x.0).collect());
        Ok(())
    }

    fn stage_import(&mut self, req: u64, items: &[(MediaId, u32)]) -> Result<(), RejectReason> {
        if !self.cut_imports.is_empty() || self.staged.is_some() {
            return Err(RejectReason::Busy);
        }
        let mut staged = Vec::with_capacity(items.len());
        let mut incoming = 0u64;
        for &(id, rows) in items {
            if self.failed.contains(&id) || self.flights.iter().any(|f| f.ids.contains(&id)) {
                return Err(RejectReason::Busy);
            }
            let bytes = if let Some(cache) = &self.cache {
                let cost = cache
                    .bytes_per_token
                    .ok_or(RejectReason::Unsupported)?
                    .checked_mul(u64::from(rows))
                    .filter(|&n| n != 0)
                    .ok_or(RejectReason::Invalid)?;
                if let Some(&existing) = cache.costs.get(&id) {
                    if existing != cost {
                        return Err(RejectReason::Invalid);
                    }
                } else {
                    incoming = incoming.checked_add(cost).ok_or(RejectReason::Invalid)?;
                }
                cost
            } else {
                0
            };
            staged.push((id, bytes));
        }
        if let Some(cache) = &mut self.cache {
            let mut used = cache
                .costs
                .values()
                .copied()
                .fold(incoming, u64::saturating_add);
            if used > cache.capacity {
                // Reclaim idle embeddings through ordinary ordered eviction
                // before retry. A still-resident row cannot be overwritten.
                let protected: HashSet<_> = items.iter().map(|entry| entry.0).collect();
                for id in &cache.idle {
                    if !protected.contains(id)
                        && let Some(cost) = cache.costs.remove(id)
                    {
                        used = used.saturating_sub(cost);
                        if used <= cache.capacity {
                            break;
                        }
                    }
                }
                return Err(RejectReason::Busy);
            }
        }
        self.cut_imports.insert(req, staged);
        Ok(())
    }

    fn commit_import(&mut self, req: u64) {
        let Some(staged) = self.cut_imports.remove(&req) else {
            return;
        };
        if let Some(cache) = &mut self.cache {
            let active: HashSet<_> = staged.iter().map(|entry| entry.0).collect();
            cache.idle.retain(|id| !active.contains(id));
            cache.costs.extend(staged.iter().copied());
        }
        let ids: Vec<_> = staged.into_iter().map(|entry| entry.0).collect();
        self.prefetched.extend(ids.iter().copied());
        for id in &ids {
            self.pending_pixels.remove(id);
        }
        self.cut_pins.insert(req, ids);
    }

    fn reserve_cached(&mut self, req: u64, ids: Vec<MediaId>) -> bool {
        self.reserve_cached(req, ids)
    }
    fn try_reserve(
        &mut self,
        req: u64,
        pixels: &mut Vec<MediaPixels>,
    ) -> Result<bool, &'static str> {
        self.try_reserve(req, pixels)
    }
    fn submitted(&self, req: u64) -> bool {
        self.submitted(req)
    }
    fn ready(&self, req: u64) -> Result<bool, &'static str> {
        self.ready(req)
    }
    fn release(&mut self, req: u64) {
        self.release(req);
    }
    fn register(&mut self, pixels: MediaPixels) {
        self.register(pixels);
    }
    fn batch_policy(&self) -> VisionBatchPolicy {
        self.batch_policy()
    }
    fn set_batch_policy(&mut self, policy: VisionBatchPolicy) {
        self.set_batch_policy(policy);
    }
}

impl ReplicaComponent for MediaComponent {
    fn movability(&self, _: keel_engine_protocol::CutPhase) -> crate::component::Movability {
        // Embeddings travel in the engine state, independently of the RGB ring.
        crate::component::Movability::Stateless
    }

    fn ports(&self, ports: &mut crate::ComponentPorts) {
        ports.provide::<Self, dyn MediaPort>(|c| c);
    }

    fn required_aux_id(
        &self,
        engine: &keel_engine_protocol::Capabilities,
        decode: bool,
    ) -> Option<&str> {
        (!decode && engine.has_feature(crate::planning::VISION_BATCH_V1)).then_some("vision")
    }

    fn advertise(&self, registration: &mut crate::ComponentRegistration<'_>) {
        registration.enable(crate::planning::VISION_BATCH_V1);
        registration.enable(crate::planning::VISION_ASYNC_V1);
        if let Some(tokens) = self
            .cache
            .as_ref()
            .and_then(|budget| budget.capacity.checked_div(budget.bytes_per_token?))
        {
            registration.capacity("vision_cache_tokens", tokens);
        }
    }

    fn required_features(&self) -> &'static [&'static str] {
        &[crate::planning::VISION_BATCH_V1]
    }

    fn role_binding(&mut self) -> Option<&mut dyn RoleBinding> {
        Some(self)
    }

    fn plan_check(&self) -> Option<PlanCheck> {
        self.plan_check
    }

    fn name(&self) -> &'static str {
        COMPONENT
    }

    fn attach(&mut self, host: &mut dyn ComponentHost) -> Result<(), ComponentError> {
        if self.handle.is_some() {
            // Re-attach after a slave replacement: the replica re-attaches the buffer itself.
            return Ok(());
        }
        let aux = host.alloc_buffer(BufferPurpose::new("media-input"), self.ring_bytes()?)?;
        let handle = host
            .aux_buffer(aux.buf_id)
            .ok_or_else(|| ComponentError::Host {
                reason: "media input buffer is not registered".into(),
            })?;
        self.buf_id = Some(aux.buf_id);
        self.handle = Some(handle);
        Ok(())
    }

    fn detach(&mut self, host: &mut dyn ComponentHost) {
        if let Some(buf_id) = self.buf_id.take() {
            host.detach_buffer(buf_id);
            self.handle = None;
        }
    }

    fn admit(&self, seq: &SeqView<'_>, _sched: &SchedView<'_>) -> Gate {
        // Admit Prefill only once every uncached media digest it references has been
        // prefetched onto the slave; block both ring-deferred and unregistered digests.
        let unready = matches!(seq.phase, Phase::Prefill { .. })
            && seq.media.iter().any(|m| {
                u64::from(m.span.1) > seq.committed
                    && (!self.prefetched.contains(&m.digest)
                        || self.flights.iter().any(|f| f.ids.contains(&m.digest)))
            });
        if unready { Gate::Blocked } else { Gate::Ready }
    }

    fn step_ops(
        &mut self,
        cx: &mut OpCx<'_>,
        ops: &mut Vec<SlotOp>,
    ) -> Result<OpSchedule, ComponentError> {
        self.rollback_staged();
        if !ops.is_empty() {
            return Ok(OpSchedule::Inline);
        }
        if self.has_waiting_batch() {
            let (text, decode) = cx.token_demand(&|seq| {
                seq.media.iter().all(|item| {
                    u64::from(item.span.1) <= seq.committed || self.is_media_ready(&item.digest)
                })
            });
            self.schedule(cx.policy, text, decode, cx.tpot_us);
        }
        self.collect_ops(cx.seqs, ops);
        if let Some((cap, oversized)) = self.take_oversized() {
            for seq in cx.seqs {
                if (seq.queued || matches!(seq.phase, Phase::Loading | Phase::Prefill { .. }))
                    && seq.media.iter().any(|m| {
                        (seq.queued || u64::from(m.span.1) > seq.committed)
                            && oversized.contains(&m.digest)
                    })
                {
                    cx.reject(
                        seq.req,
                        format!("media image payload exceeds media_buffer_bytes ({cap})"),
                    );
                }
            }
        }
        Ok(if ops.is_empty() {
            OpSchedule::Inline
        } else {
            OpSchedule::Dedicated
        })
    }

    fn next_deadline(&self) -> Option<Instant> {
        self.deadline()
    }

    fn on_submitted(&mut self, step: &SubmittedStep<'_>) {
        if let Some(staged) = self.staged.take() {
            if let Some(cache) = &mut self.cache {
                for id in staged.evicted_ids {
                    cache.costs.remove(&id);
                    cache.idle.retain(|i| *i != id);
                }
            }
            if staged.vision_batch {
                self.waited_rounds = 0;
                self.text_due = true;
            } else if !step.members.is_empty() {
                self.text_due = false;
                if self.deadline().is_some() {
                    self.waited_rounds = self.waited_rounds.saturating_add(1);
                }
            } else if staged.text_turn || !staged.prefetched_ids.is_empty() {
                self.text_due = false;
            }
            if !staged.prefetched_ids.is_empty() {
                for id in &staged.prefetched_ids {
                    self.pending_pixels.remove(id);
                }
                self.flights.push_back(MediaFlight {
                    ticket: step.ticket,
                    ranges: staged.ranges,
                    ids: staged.prefetched_ids,
                });
            }
        }
    }

    fn on_not_submitted(&mut self) {
        // The ready count precedes page and component validation. A text
        // turn that cannot run must not block the next urgent encoder batch.
        if self.staged.as_ref().is_some_and(|s| s.text_turn) {
            self.text_due = false;
        }
        self.rollback_staged();
    }

    fn on_completion(&mut self, cx: &mut CompletionCx<'_>, comp: &Completion) {
        if comp.op_faults.iter().any(|fault| fault.slot == u32::MAX)
            && let Some(ids) = self.flight_ids(comp.ticket)
        {
            cx.host.fail_active(
                &|seq| {
                    matches!(seq.phase, Phase::Loading | Phase::Prefill { .. })
                        && seq.media.iter().any(|m| ids.contains(&m.digest))
                },
                "vision encoding failed",
            );
        }
        self.complete_batch(comp);
    }

    fn on_seq_end(&mut self, req: u64, _end: SeqEnd) {
        self.cut_pins.remove(&req);
        self.cut_imports.remove(&req);
    }

    fn prepare_profile_change(&mut self) -> bool {
        if !self.reservations.is_empty() || !self.flights.is_empty() {
            return false;
        }
        self.rollback_staged();
        // Uncharged entries are evicted by collect_ops. Keep their IDs
        // until submission so ring backpressure can roll the eviction back.
        if let Some(cache) = &mut self.cache {
            cache.costs.clear();
        }
        self.prefetched.is_empty()
    }

    fn on_profile_activated(&mut self, caps: &keel_engine_protocol::Capabilities) {
        if !caps.has_feature(crate::planning::VISION_BATCH_V1) {
            self.on_slave_reset();
        }
    }

    fn on_slave_reset(&mut self) {
        self.rollback_staged();
        if let Some(cache) = &mut self.cache {
            cache.costs.clear();
            cache.idle.clear();
        }
        self.round = None;
        self.waited_rounds = 0;
        self.text_due = false;
        self.cut_pins.clear();
        self.cut_imports.clear();
        self.reservations.clear();
        self.pending_pixels.clear();
        self.failed.clear();
        self.flights.clear();
        self.prefetched.clear();
        self.in_flight_ranges.clear();
        self.write_cursor = 0;
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::planning::SharedMapping;

    use super::*;

    #[test]
    fn wide_rings_respect_each_input_descriptor_limit() {
        let cap = 1usize << 33;
        assert_eq!(
            MediaComponent::input_size(u32::MAX as usize, cap),
            Some((u32::MAX, 1 << 32))
        );
        assert_eq!(MediaComponent::input_size(1 << 32, cap), None);
        assert_eq!(MediaComponent::input_size(0, cap), None);
        assert_eq!(MediaComponent::input_size(1, RANGE_ALIGN - 1), None);
        assert!(MediaComponent::new(usize::MAX).ring_bytes().is_err());
    }

    #[test]
    fn checkpoint_keeps_split_embeddings_and_deduplicates_later_occurrences() {
        let mut media = vec![
            MediaInput {
                span: (1, 6),
                digest: [3; 16],
            },
            MediaInput {
                span: (6, 14),
                digest: [2; 16],
            },
            MediaInput {
                span: (16, 20),
                digest: [1; 16],
            },
            MediaInput {
                span: (22, 30),
                digest: [2; 16],
            },
        ];
        assert_eq!(
            cut_media(&media, 9, 30).unwrap(),
            vec![("01".repeat(16), 4), ("02".repeat(16), 8)]
        );
        assert_eq!(cut_items(&media, 20, 30).unwrap(), vec![([2; 16], 8)]);
        assert!(cut_items(&media, 30, 30).unwrap().is_empty());
        assert!(cut_items(&media, 40, 30).unwrap().is_empty());
        assert!(matches!(
            cut_items(&media, 5, 29),
            Err(RejectReason::Invalid)
        ));
        media[1].span.1 -= 1;
        assert!(matches!(
            cut_items(&media, 5, 30),
            Err(RejectReason::Invalid)
        ));
    }

    #[test]
    fn checkpoint_keeps_unpublished_embeddings_invisible_and_frozen_ones_pinned() {
        let mut media = ring(65536);
        media.buf_id = Some(crate::planning::BufferId(3));
        media.enable_token_reuse(64, 8, |_| 8);
        let a = [1; 16];
        let b = [2; 16];
        assert!(matches!(
            media.pin_source(1, &[(a, 8)]),
            Err(RejectReason::Busy)
        ));
        media.stage_import(1, &[(a, 8)]).unwrap();
        assert!(!media.is_media_ready(&a));
        media.on_seq_end(1, SeqEnd::Cancelled);
        assert!(media.cache.as_ref().unwrap().costs.is_empty());
        media.stage_import(2, &[(a, 8)]).unwrap();
        media.commit_import(2);
        assert!(media.is_media_ready(&a));
        media.pin_source(3, &[(a, 8)]).unwrap();
        media.on_seq_end(2, SeqEnd::Cancelled);
        let mut ops = vec![];
        media.collect_ops(&[], &mut ops);
        assert!(ops.is_empty());
        media.on_not_submitted();
        assert!(matches!(
            media.stage_import(4, &[(b, 1)]),
            Err(RejectReason::Busy)
        ));
        assert!(matches!(
            media.stage_import(4, &[(a, 7)]),
            Err(RejectReason::Invalid)
        ));
        media.on_seq_end(3, SeqEnd::Handoff);
        media.collect_ops(&[], &mut ops);
        media.on_not_submitted();
        assert!(matches!(
            media.stage_import(4, &[(b, 1)]),
            Err(RejectReason::Busy)
        ));
        media.collect_ops(&[], &mut ops);
        assert!(matches!(&ops[..], [SlotOp::EvictMedia {media_id}] if *media_id == a));
        media.on_submitted(&SubmittedStep {
            ticket: Ticket(4),
            members: &[],
        });
        media.stage_import(4, &[(b, 1)]).unwrap();
        media.commit_import(4);
        assert!(media.is_media_ready(&b));
        media.on_slave_reset();
        assert!(media.cut_pins.is_empty());
        assert!(!media.is_media_ready(&b));
    }

    fn ring(byte_len: usize) -> MediaComponent {
        let (mapping, fd) =
            SharedMapping::create(c"keel-media-alloc-test", byte_len).expect("shared mapping");
        let mut component = MediaComponent::new(byte_len);
        component.handle = Some(AuxBufferHandle {
            mapping: Arc::new(mapping),
            fd: Arc::new(fd),
        });
        component
    }

    #[test]
    fn vision_round_deduplicates_and_waits_for_ticket_before_prefill() {
        let mut comp = ring(65536);
        comp.buf_id = Some(crate::planning::BufferId(1));
        let pixels = |id| MediaPixels {
            media_id: [id; 16],
            width: 16,
            height: 16,
            grid_h: 1,
            grid_w: 1,
            rgb8: vec![id; 768],
        };
        comp.reserve(7, vec![pixels(1), pixels(2)]).unwrap();
        comp.reserve(8, vec![pixels(2)]).unwrap();
        let mut ops = Vec::new();
        comp.collect_ops(&[], &mut ops);
        assert_eq!(ops.len(), 2);
        assert!(
            ops.iter()
                .all(|op| matches!(op, SlotOp::PrefetchMedia { flags: 1, .. }))
        );
        comp.on_not_submitted();
        assert!(!comp.submitted(7));
        ops.clear();
        comp.collect_ops(&[], &mut ops);
        comp.on_submitted(&SubmittedStep {
            ticket: Ticket(17),
            members: &[],
        });
        assert!(comp.submitted(7));
        assert!(!comp.ready(7).unwrap());
        assert!(!comp.ready(8).unwrap());
        comp.release(7);
        ops.clear();
        comp.collect_ops(&[], &mut ops);
        assert!(ops.is_empty());
        comp.on_not_submitted();
        assert_eq!(comp.in_flight_ranges.len(), 2);
        comp.complete_batch(&Completion {
            writes: Vec::new(),
            ticket: Ticket(17),
            op_faults: Vec::new(),
            results: Vec::new(),
        });
        assert!(comp.ready(8).unwrap());
        assert!(comp.in_flight_ranges.is_empty());
        ops.clear();
        comp.collect_ops(&[], &mut ops);
        assert!(matches!(&ops[..], [SlotOp::EvictMedia { media_id }] if *media_id == [1;16]));
    }

    #[test]
    fn embedding_budget_keeps_live_images_and_evicts_before_replacement() {
        let mut media = ring(65536);
        media.buf_id = Some(crate::planning::BufferId(3));
        media.enable_reuse(100, |p| Some(u64::from(p.grid_w) * 50));
        let pixels = |id| MediaPixels {
            media_id: [id; 16],
            width: 16,
            height: 16,
            grid_h: 1,
            grid_w: 1,
            rgb8: vec![id; 768],
        };
        media.reserve(1, vec![pixels(1), pixels(2)]).unwrap();
        let mut waiting = vec![pixels(3)];
        assert!(!media.try_reserve(3, &mut waiting).unwrap());
        assert_eq!(waiting.len(), 1);
        let mut oversized = vec![pixels(1), pixels(2), pixels(3)];
        assert!(media.try_reserve(4, &mut oversized).is_err());
        let mut ops = Vec::new();
        media.collect_ops(&[], &mut ops);
        media.on_submitted(&SubmittedStep {
            ticket: Ticket(1),
            members: &[],
        });
        assert!(!media.reserve_cached(2, vec![[1; 16]]));
        media.complete_batch(&Completion {
            writes: Vec::new(),
            ticket: Ticket(1),
            op_faults: vec![],
            results: vec![],
        });
        media.release(1);
        ops.clear();
        media.collect_ops(&[], &mut ops);
        media.on_not_submitted();
        assert!(ops.is_empty());
        assert!(media.reserve_cached(2, vec![[1; 16]]));
        assert!(media.try_reserve(3, &mut waiting).unwrap());
        assert!(waiting.is_empty());
        media.collect_ops(&[], &mut ops);
        assert!(matches!(&ops[..], [SlotOp::EvictMedia { media_id: a }] if *a == [2;16]));
        media.on_not_submitted();
        ops.clear();
        media.collect_ops(&[], &mut ops);
        assert_eq!(ops.len(), 1);
        media.on_submitted(&SubmittedStep {
            ticket: Ticket(2),
            members: &[],
        });
        assert!(media.ready(2).unwrap());
        media.complete_batch(&Completion {
            writes: Vec::new(),
            ticket: Ticket(2),
            op_faults: vec![],
            results: vec![],
        });
        ops.clear();
        media.collect_ops(&[], &mut ops);
        assert!(matches!(&ops[..], [SlotOp::PrefetchMedia {media_id,..}] if *media_id == [3;16]));
        media.on_submitted(&SubmittedStep {
            ticket: Ticket(3),
            members: &[],
        });
        media.complete_batch(&Completion {
            writes: vec![],
            ticket: Ticket(3),
            op_faults: vec![],
            results: vec![],
        });
        assert!(media.ready(3).unwrap());
        assert!(!media.reserve_cached(4, vec![[2; 16]]));
        media.on_slave_reset();
        assert!(!media.reserve_cached(4, vec![[1; 16]]));
    }

    #[test]
    fn vision_wait_budget_counts_text_rounds_and_forces_progress() {
        let mut media = ring(65536);
        media.buf_id = Some(crate::planning::BufferId(1));
        media.policy.max_wait_time = Duration::from_secs(5);
        media.policy.max_wait_rounds = 1;
        let mut policy = crate::DefaultPolicy::default();
        let pixels = MediaPixels {
            media_id: [3; 16],
            width: 16,
            height: 16,
            grid_h: 1,
            grid_w: 1,
            rgb8: vec![1; 768],
        };
        media.reserve(7, vec![pixels]).unwrap();
        let mut ops = Vec::new();
        media.schedule(&mut policy, 4, 4, 4000);
        media.collect_ops(&[], &mut ops);
        assert!(ops.is_empty());
        media.on_not_submitted();
        assert_eq!(media.waited_rounds, 0);
        media.waited_rounds = 1;
        media.schedule(&mut policy, 4, 4, 4000);
        media.collect_ops(&[], &mut ops);
        assert!(matches!(&ops[..], [SlotOp::PrefetchMedia { .. }]));
    }

    #[test]
    fn urgent_vision_burst_yields_one_text_turn_and_recovers_from_blocked_text() {
        let mut media = ring(65536);
        media.buf_id = Some(crate::planning::BufferId(1));
        media.policy.max_wait_rounds = 0;
        media.policy.max_images = 1;
        let mut policy = crate::DefaultPolicy::default();
        for id in 0..4 {
            media
                .reserve(
                    id,
                    vec![MediaPixels {
                        media_id: [id as u8; 16],
                        width: 16,
                        height: 16,
                        grid_h: 1,
                        grid_w: 1,
                        rgb8: vec![1; 768],
                    }],
                )
                .unwrap();
        }
        let mut issue = |media: &mut MediaComponent, text| {
            media.schedule(&mut policy, text, text, 4000);
            let mut ops = Vec::new();
            media.collect_ops(&[], &mut ops);
            ops.iter()
                .filter(|op| matches!(op, SlotOp::PrefetchMedia { .. }))
                .count()
        };
        let finish = |media: &mut MediaComponent, ticket| {
            media.on_submitted(&SubmittedStep {
                ticket,
                members: &[],
            });
            media.complete_batch(&Completion {
                writes: Vec::new(),
                ticket,
                op_faults: vec![],
                results: vec![],
            });
        };
        assert_eq!(issue(&mut media, 2), 1);
        finish(&mut media, Ticket(1));
        assert_eq!(issue(&mut media, 2), 0);
        media.on_not_submitted();
        assert_eq!(issue(&mut media, 2), 1);
        finish(&mut media, Ticket(2));
        assert_eq!(issue(&mut media, 0), 1);
        finish(&mut media, Ticket(3));
        assert_eq!(issue(&mut media, 2), 0);
        media.on_submitted(&SubmittedStep {
            ticket: Ticket(4),
            members: &[crate::MemberView {
                slot: 0,
                req: 5,
                position: 1,
                tokens_offset: 0,
                tokens_len: 0,
                input_source: crate::planning::InputSource::UseLastSampled,
                spec_width: 0,
            }],
        });
        assert_eq!(issue(&mut media, 2), 1);
    }

    #[test]
    fn reserved_and_direct_pixels_take_turns_even_when_text_needs_a_media_dependency() {
        let mut media = ring(65536);
        media.buf_id = Some(crate::planning::BufferId(1));
        media.policy.max_wait_rounds = 0;
        media.policy.max_images = 1;
        let pixels = |id| MediaPixels {
            media_id: [id; 16],
            width: 16,
            height: 16,
            grid_h: 1,
            grid_w: 1,
            rgb8: vec![1; 768],
        };
        media.register(pixels(1));
        media.reserve(2, vec![pixels(2), pixels(3)]).unwrap();
        let direct = [crate::MediaInput {
            digest: [1; 16],
            span: (0, 2),
        }];
        let seqs = [SeqFacts {
            epoch: 0,
            req: 1,
            phase: Phase::Prefill { next: 0 },
            committed: 0,
            upper: 0,
            in_flight: 0,
            prompt: &[1, 2],
            emitted: &[],
            replayed_emitted_len: 0,
            draft_tokens: &[],
            media: &direct,
            last_prefill_chunk: 0,
            has_handoff_resume: false,
            lookahead_blocked: false,
            queued: false,
        }];
        let mut policy = crate::DefaultPolicy::default();
        for id in [2, 1, 3] {
            let mut ops = Vec::new();
            media.schedule(&mut policy, 0, 0, 0);
            media.collect_ops(&seqs, &mut ops);
            assert!(
                matches!(ops.as_slice(), [SlotOp::PrefetchMedia { media_id, .. }] if *media_id == [id;16])
            );
            let ticket = Ticket(u64::from(id));
            media.on_submitted(&SubmittedStep {
                ticket,
                members: &[],
            });
            media.complete_batch(&Completion {
                writes: Vec::new(),
                ticket,
                op_faults: vec![],
                results: vec![],
            });
        }
    }

    #[test]
    fn alloc_range_avoids_in_flight_overlap_and_wraps() {
        let mut stage = ring(4096);

        let r1 = stage.alloc_range(1536).expect("first alloc");
        assert_eq!(r1, (0, 1536));

        let r2 = stage.alloc_range(1536).expect("second alloc");
        assert_eq!(r2, (1536, 3072));

        // Only 1024 bytes remain at the tail and [0, 3072) is in flight, so 1536 cannot fit.
        assert_eq!(stage.alloc_range(1536), None);

        // Smaller allocation fits in the trailing 1024 bytes.
        let r3 = stage.alloc_range(1024).expect("tail alloc");
        assert_eq!(r3, (3072, 4096));
        assert_eq!(stage.write_cursor, 0);

        // Releasing r1 frees [0, 1536); r2 and r3 remain protected.
        stage.release_ranges(&[r1]);
        assert_eq!(stage.alloc_range(2048), None);
        let r4 = stage
            .alloc_range(1536)
            .expect("wrapped alloc after release");
        assert_eq!(r4, (0, 1536));

        // Releasing r2 allows allocating across the middle gap without touching r4 or r3.
        stage.release_ranges(&[r2]);
        let r5 = stage.alloc_range(1024).expect("middle gap alloc");
        assert_eq!(r5, (1536, 2560));

        // Releasing r4 while write_cursor is at 2560 tests wrapping across write_cursor
        // when [0, 1536) is free and [1536, 4096) is occupied.
        stage.release_ranges(&[r4]);
        let r6 = stage.alloc_range(1536).expect("wrap before cursor");
        assert_eq!(r6, (0, 1536));
    }

    #[test]
    fn active_media_prioritized_over_queued_and_unregistered_digest_blocked() {
        use crate::planning::{BufferId, Capabilities};
        use crate::{MediaInput, PrefillRequestDirective};

        let mut comp = ring(4096);
        comp.buf_id = Some(BufferId(1));

        let queued_id = [0x01u8; 16];
        let active_id = [0x02u8; 16];
        let missing_id = [0x03u8; 16];

        // Each image takes 3072 bytes so only one fits in the 4096-byte ring per step.
        comp.register(MediaPixels {
            media_id: queued_id,
            width: 32,
            height: 32,
            grid_h: 2,
            grid_w: 2,
            rgb8: vec![0xAA; 3072],
        });
        comp.register(MediaPixels {
            media_id: active_id,
            width: 32,
            height: 32,
            grid_h: 2,
            grid_w: 2,
            rgb8: vec![0xBB; 3072],
        });

        let queued_media = [MediaInput {
            span: (0, 2),
            digest: queued_id,
        }];
        let active_media = [MediaInput {
            span: (0, 2),
            digest: active_id,
        }];
        let missing_media = [MediaInput {
            span: (0, 2),
            digest: missing_id,
        }];
        let prompt = [1u32, 2, 3, 4];

        // Queued request appears before active request in `seqs`; active must still win the ring.
        let seqs = [
            SeqFacts {
                epoch: 0,
                req: 1,
                phase: Phase::Admitting,
                committed: 0,
                upper: 0,
                in_flight: 0,
                prompt: &prompt,
                emitted: &[],
                replayed_emitted_len: 0,
                draft_tokens: &[],
                media: &queued_media,
                last_prefill_chunk: 0,
                has_handoff_resume: false,
                lookahead_blocked: false,
                queued: true,
            },
            SeqFacts {
                epoch: 0,
                req: 2,
                phase: Phase::Prefill { next: 0 },
                committed: 0,
                upper: 0,
                in_flight: 0,
                prompt: &prompt,
                emitted: &[],
                replayed_emitted_len: 0,
                draft_tokens: &[],
                media: &active_media,
                last_prefill_chunk: 0,
                has_handoff_resume: false,
                lookahead_blocked: false,
                queued: false,
            },
        ];

        let mut ops = Vec::new();
        comp.collect_ops(&seqs, &mut ops);
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            SlotOp::PrefetchMedia { media_id, .. } => assert_eq!(*media_id, active_id),
            other => panic!("expected PrefetchMedia for active request, got {other:?}"),
        }

        let dummy_caps = Capabilities {
            scheduling: Default::default(),
            replay: None,
            protocol_version: 1,
            engine_name: "t".into(),
            build_id: "1".into(),
            model_id: "t".into(),
            cache_compat: "0".repeat(32),
            page_tokens: 4,
            vocab_size: 16,
            max_seqs: 4,
            max_batch_tokens: 16,
            max_queue_depth: 2,
            modes: Vec::new(),
            features: Vec::new(),
            kv_kinds: Vec::new(),
            buckets: Vec::new(),
            extensions: serde_json::Value::Null,
        };
        let sched = SchedView {
            caps: &dummy_caps,
            ready: &[],
            in_flight_steps: 0,
        };
        fn make_view<'a>(
            prompt: &'a [u32],
            media: &'a [MediaInput],
            committed: u64,
        ) -> SeqView<'a> {
            SeqView {
                id: 10,
                slot: 0,
                phase: Phase::Prefill { next: committed },
                committed,
                upper: committed,
                in_flight: 0,
                drafted: false,
                can_chain_draft: false,
                drafted_width: 0,
                has_sampled: false,
                generated: 0,
                max_new_tokens: 4,
                tokens: prompt,
                media,
                prompt_len: 4,
                priority: 0,
                prefill_only: false,
                wait_ms: 0,
                service_age: Default::default(),
                prefill_directive: PrefillRequestDirective::default(),
                constraint_pending: false,
                constraint_host_cursor: false,
                constraint_in_self_loop: false,
            }
        }

        // Active image is prefetched -> Ready.
        assert_eq!(
            comp.admit(&make_view(&prompt, &active_media, 0), &sched),
            Gate::Ready
        );
        // Queued image was deferred (ring full) -> Blocked.
        assert_eq!(
            comp.admit(&make_view(&prompt, &queued_media, 0), &sched),
            Gate::Blocked
        );
        // Unregistered digest not in pending_pixels -> Blocked (never silently admitted).
        assert_eq!(
            comp.admit(&make_view(&prompt, &missing_media, 0), &sched),
            Gate::Blocked
        );
        // Span already covered by KV prefix hit (span.1 == 2 <= committed == 2) -> Ready.
        assert_eq!(
            comp.admit(&make_view(&prompt, &missing_media, 2), &sched),
            Gate::Ready
        );
    }

    #[test]
    fn cancelled_inflight_vision_failure_reclaims_embedding_budget_immediately() {
        let mut comp = ring(65536);
        comp.buf_id = Some(crate::planning::BufferId(1));
        // Capacity fits exactly one 1024-byte embedding.
        comp.enable_reuse(1024, |_| Some(1024));
        let pixels = |id| MediaPixels {
            media_id: [id; 16],
            width: 16,
            height: 16,
            grid_h: 1,
            grid_w: 1,
            rgb8: vec![id; 768],
        };
        comp.reserve(1, vec![pixels(1)]).unwrap();
        let mut ops = Vec::new();
        comp.collect_ops(&[], &mut ops);
        comp.on_submitted(&SubmittedStep {
            ticket: Ticket(10),
            members: &[],
        });
        // Cancel req 1 while its Vision batch is still in flight.
        comp.release(1);
        // Vision batch fails with slot=u32::MAX -> budget must be reclaimed immediately.
        comp.complete_batch(&Completion {
            writes: Vec::new(),
            ticket: Ticket(10),
            op_faults: vec![crate::planning::OpFault {
                op_index: 0,
                slot: u32::MAX,
                code: 30,
            }],
            results: Vec::new(),
        });
        // A new full-capacity reservation must succeed immediately without waiting for collect_ops.
        comp.reserve(2, vec![pixels(2)])
            .expect("budget must be reclaimed after cancelled in-flight vision failure");
    }
}
