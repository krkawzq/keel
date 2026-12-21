use std::{collections::HashMap, ops::Range, sync::Arc, time::Duration};

use keel_multithread::Group;
use parking_lot::Mutex;

use crate::{
    Chunk, ChunkClass, ChunkEntry, ChunkKey, ChunkPolicy, ChunkStore, Error, Inflight, LookupItem,
    PendingLookup, PieceKind, Rendered, Result, Scan, Tokenizer,
    chunk::{chunk_key, validated_chunks},
    inflight::{Flight, Lease},
};

const PARALLEL_BYTES: usize = 1 << 10;
const WORK_BYTES: usize = 8 << 10;

pub struct Parts<'a> {
    pub tokenizer: &'a Tokenizer,
    pub policy: &'a dyn ChunkPolicy,
    pub store: Option<&'a dyn ChunkStore>,
    pub inflight: Option<&'a Inflight>,
    /// Expected worker time to encode one KiB of missing text. When set, [`tokenize`]
    /// submits the encoding units with [`Plan::estimate`], so a lane ordered by service
    /// charges a large request for its encoding before it runs. The cost depends on the
    /// tokenizer and the machine; the model component or the deployment calibrates it.
    pub encode_per_kib: Option<Duration>,
}

pub trait MediaExpander {
    /// Append the complete expansion for one slot.
    fn expand(&self, item: usize, out: &mut Vec<u32>) -> Result<()>;
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Tokens {
    pub ids: Vec<u32>,
    pub media: Vec<MediaSpan>,
    pub chunks: Vec<ChunkSpan>,
    pub stats: Stats,
}

#[derive(Debug, PartialEq, Eq)]
pub struct MediaSpan {
    pub item: usize,
    pub tokens: Range<usize>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct ChunkSpan {
    pub key: Option<ChunkKey>,
    pub class: ChunkClass,
    pub bytes: Range<usize>,
    pub tokens: Range<usize>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Cacheable chunks returned by the store.
    pub hits: usize,
    /// Cacheable chunks resolved through the encoding path.
    pub misses: usize,
    /// Misses that reused at least one fragment from an overlapping encode.
    pub waited: usize,
    /// Bytes in fragments encoded by this request, including uncached chunks.
    pub encoded_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Scan,
    Chunks,
    Keys,
    Lookup,
    Encode,
    Assemble,
}

/// Tokenizes on the calling thread: plans, encodes the units as one batch of the group's
/// tasks and waits for them (helping when called on a worker), then assembles.
pub fn tokenize(
    rendered: &Rendered,
    parts: &Parts<'_>,
    media: &dyn MediaExpander,
    group: &Group,
) -> Result<Tokens> {
    tokenize_with_observer(rendered, parts, media, group, |_| {})
}

/// [`tokenize`], reporting each completed stage. Encode includes scheduling the units.
pub fn tokenize_with_observer(
    rendered: &Rendered,
    parts: &Parts<'_>,
    media: &dyn MediaExpander,
    group: &Group,
    mut finished: impl FnMut(Stage),
) -> Result<Tokens> {
    let plan = plan_observed(rendered, parts, group, &mut finished)?;
    let encoded = if plan.units() == 0 {
        Vec::new()
    } else {
        let tokenizer = parts.tokenizer;
        let encode = |unit| encode_unit(&plan, unit, tokenizer, rendered, group);
        let encoded = group.scope(|scope| {
            match parts.encode_per_kib {
                Some(per_kib) => {
                    scope.spawn_batch_estimated(0..plan.units(), plan.estimate(per_kib), encode)
                }
                None => scope.spawn_batch(0..plan.units(), encode),
            }
            .join()
        })?;
        let encoded = encoded.into_iter().collect::<Result<Vec<_>>>()?;
        finished(Stage::Encode);
        encoded
    };
    let tokens = assemble(&plan, encoded, rendered, parts, media, group)?;
    finished(Stage::Assemble);
    Ok(tokens)
}

/// A prompt's tokenization between stages: chunks resolved against the cache, asynchronous
/// remote gathers submitted, in-flight encodes claimed, and the definite missing text split
/// into work units.
///
/// When the missing text does not qualify for parallel encoding (less than 1 KiB, or a
/// single unit), planning encodes it directly and [`Plan::units`] is zero. Otherwise each
/// unit is encoded by [`encode_unit`], typically as one task of a batch (overlapping with
/// any in-flight remote gathers), and the results go to [`assemble`] in unit order. A plan
/// owns everything it holds; its in-flight claims last until it is dropped, so drop it after
/// assembling.
pub struct Plan {
    scan: Scan,
    slots: Vec<Slot>,
    units: Vec<Unit>,
    /// The units encoded during planning.
    encoded: Option<Vec<Encoded>>,
    /// Asynchronous remote lookups submitted during planning and completed in [`assemble`].
    pending: Mutex<Option<PendingState>>,
    stats: Stats,
}

impl Plan {
    /// Whether assembly has a deferred remote lookup, including completed
    /// transfers whose staging buffers still need validation.
    pub fn has_pending(&self) -> bool {
        matches!(*self.pending.lock(), Some(PendingState::Inflight(_)))
    }

    /// Wait for remote gathers without occupying a compute worker. Pass the
    /// executor's sleep-until constructor. Cancellation leaves the lookup in
    /// the plan, and dropping the plan retires its pending staging leases.
    ///
    /// Encoding may overlap the wait. Afterwards run [`assemble`] on the
    /// compute pool to validate bytes and handle misses. Custom stores that
    /// omit [`PendingLookup::readiness`] still wait inside `assemble`.
    pub async fn wait_pending<F>(&self, mut sleep_until: impl FnMut(std::time::Instant) -> F)
    where
        F: Future<Output = ()>,
    {
        use std::task::Poll;

        let waits: Vec<_> = {
            let pending = self.pending.lock();
            let Some(PendingState::Inflight(batches)) = pending.as_ref() else {
                return;
            };
            batches
                .iter()
                .enumerate()
                .filter_map(|(index, batch)| batch.lookup.readiness().map(|wait| (index, wait)))
                .collect()
        };
        for (index, (deadline, mut ready)) in waits {
            let mut timer = std::pin::pin!(sleep_until(deadline));
            let expired = std::future::poll_fn(|cx| {
                if ready.as_mut().poll(cx).is_ready() {
                    Poll::Ready(false)
                } else {
                    timer.as_mut().poll(cx).map(|()| true)
                }
            })
            .await;
            if expired && let Some(PendingState::Inflight(batches)) = self.pending.lock().as_mut() {
                batches[index].lookup.expire();
            }
        }
    }

    /// Units left to encode before assembling.
    pub fn units(&self) -> usize {
        if self.encoded.is_some() {
            0
        } else {
            self.units.len()
        }
    }

    /// Bytes of text in the units left to encode.
    pub fn unit_bytes(&self) -> usize {
        if self.encoded.is_some() {
            0
        } else {
            self.units.iter().map(|unit| unit.range.len()).sum()
        }
    }

    /// Expected worker time to encode the units left, at `per_kib` per KiB of text: the
    /// estimate for submitting them as one batch.
    pub fn estimate(&self, per_kib: Duration) -> Duration {
        let nanos = per_kib.as_nanos() * self.unit_bytes() as u128 / 1024;
        Duration::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX))
    }
}

/// The encoding of one work unit.
pub struct Encoded {
    fragment: Fragment,
    /// Taken from a concurrent encode of the same unit.
    reused: bool,
}

/// Scans, chunks, keys and begins looking up the prompt, claims in-flight units for definite
/// misses, and encodes the missing text directly when it does not qualify for parallel units.
pub fn plan(rendered: &Rendered, parts: &Parts<'_>, group: &Group) -> Result<Plan> {
    plan_observed(rendered, parts, group, &mut |_| {})
}

fn plan_observed(
    rendered: &Rendered,
    parts: &Parts<'_>,
    group: &Group,
    finished: &mut dyn FnMut(Stage),
) -> Result<Plan> {
    check_cancelled(group)?;
    let scan = parts.tokenizer.scan(rendered)?;
    finished(Stage::Scan);
    let eligible = parts.tokenizer.profile().eligible();
    let chunks = validated_chunks(parts.policy, rendered, &scan, eligible);
    finished(Stage::Chunks);
    let mut slots: Vec<_> = chunks
        .into_iter()
        .map(|chunk| {
            let key = (parts.store.is_some()
                && chunk.class != ChunkClass::Volatile
                && chunk.range.len() >= parts.policy.min_cached_bytes())
            .then(|| {
                chunk_key(
                    parts.tokenizer.fingerprint(),
                    rendered,
                    &scan,
                    chunk.range.clone(),
                )
            })
            .flatten();
            Slot {
                chunk,
                key,
                entry: None,
                pending: false,
                lease: None,
                work: 0..0,
            }
        })
        .collect();
    finished(Stage::Keys);
    let mut stats = Stats::default();
    let mut pending_batches = Vec::new();
    if let Some(store) = parts.store {
        let deadline = store.lookup_deadline();
        stats.hits += begin_lookup_slots(store, &mut slots, &mut pending_batches, deadline)?;
        if let Some(inflight) = parts.inflight {
            for slot in slots
                .iter_mut()
                .filter(|slot| slot.entry.is_none() && !slot.pending)
            {
                slot.lease = slot.key.map(|key| inflight.register(key));
            }
            // A concurrent publisher may have completed between our cache miss
            // and registration. Fresh leases bridge that handoff with a recheck.
            if slots
                .iter()
                .any(|slot| slot.lease.as_ref().is_some_and(|lease| lease.fresh))
            {
                stats.hits +=
                    begin_lookup_slots(store, &mut slots, &mut pending_batches, deadline)?;
            }
        }
    }
    finished(Stage::Lookup);
    check_cancelled(group)?;

    let missing_bytes: usize = slots
        .iter()
        .filter(|slot| slot.entry.is_none() && !slot.pending)
        .map(|slot| slot.chunk.range.len())
        .sum();
    let split = missing_bytes >= PARALLEL_BYTES;
    let mut units = Vec::new();
    for slot in slots
        .iter_mut()
        .filter(|slot| slot.entry.is_none() && !slot.pending)
    {
        let range = &slot.chunk.range;
        // The same key has the same leaf ranges even if one request runs inline.
        let splits = if eligible && range.len() > WORK_BYTES && (split || slot.lease.is_some()) {
            scan.splits(&rendered.text, range.clone(), WORK_BYTES)
        } else {
            Vec::new()
        };
        let first = units.len();
        let mut start = range.start;
        for end in splits.into_iter().chain([range.end]) {
            units.push(Unit {
                range: start..end,
                flight: slot
                    .lease
                    .as_ref()
                    .map(|lease| lease.unit(start - range.start..end - range.start)),
            });
            start = end;
        }
        slot.work = first..units.len();
    }
    let parallel = split && units.len() > 1;
    let pending = (!pending_batches.is_empty()).then_some(PendingState::Inflight(pending_batches));
    let mut plan = Plan {
        scan,
        slots,
        units,
        encoded: None,
        pending: Mutex::new(pending),
        stats,
    };
    if !parallel {
        let encoded = (0..plan.units.len())
            .map(|unit| encode_unit(&plan, unit, parts.tokenizer, rendered, group))
            .collect::<Result<Vec<_>>>()?;
        plan.encoded = Some(encoded);
        finished(Stage::Encode);
    }
    Ok(plan)
}

/// Encodes one work unit of a plan, or takes it from a concurrent encode of the same unit.
/// Returns [`Error::Cancelled`] once the group is cancelled.
pub fn encode_unit(
    plan: &Plan,
    unit: usize,
    tokenizer: &Tokenizer,
    rendered: &Rendered,
    group: &Group,
) -> Result<Encoded> {
    let work = plan
        .units
        .get(unit)
        .ok_or_else(|| Error::Range(format!("no work unit {unit}")))?;
    run_unit(work, &plan.scan, tokenizer, rendered, group)
}

fn run_unit(
    work: &Unit,
    scan: &Scan,
    tokenizer: &Tokenizer,
    rendered: &Rendered,
    group: &Group,
) -> Result<Encoded> {
    let encode = || {
        check_cancelled(group)?;
        let fragment = encode_range(tokenizer, rendered, scan, work.range.clone())?;
        check_cancelled(group)?;
        Ok(fragment)
    };
    let (fragment, reused) = match &work.flight {
        Some(flight) => {
            check_cancelled(group)?;
            flight.run(encode)?
        }
        None => (encode()?, false),
    };
    if reused {
        check_cancelled(group)?;
    }
    Ok(Encoded { fragment, reused })
}

/// Completes any in-flight remote gathers (encoding any that turned into misses), publishes
/// newly encoded chunks to the store, and assembles the token sequence, expanding media slots.
/// `encoded` holds one result per unit, in unit order (empty when planning encoded everything).
pub fn assemble(
    plan: &Plan,
    encoded: Vec<Encoded>,
    rendered: &Rendered,
    parts: &Parts<'_>,
    media: &dyn MediaExpander,
    group: &Group,
) -> Result<Tokens> {
    check_cancelled(group)?;
    let fragments = match &plan.encoded {
        Some(inline) if encoded.is_empty() => inline.as_slice(),
        Some(_) => return Err(Error::Range("the plan was encoded while planning".into())),
        None => encoded.as_slice(),
    };
    if fragments.len() != plan.units.len() {
        return Err(Error::Range(format!(
            "{} encoded units for {} work units",
            fragments.len(),
            plan.units.len()
        )));
    }

    let resolved = resolve_pending(plan);
    check_cancelled(group)?;
    let fallback_slots: Vec<usize> = plan
        .slots
        .iter()
        .enumerate()
        .filter_map(|(idx, slot)| {
            let missed = slot.pending
                && resolved
                    .as_ref()
                    .and_then(|map| map.get(&idx))
                    .and_then(|opt| opt.as_ref())
                    .is_none();
            missed.then_some(idx)
        })
        .collect();
    let (mut fallbacks, _fallback_leases) = if fallback_slots.is_empty() {
        (HashMap::new(), Vec::new())
    } else {
        let batch = encode_fallback_slots(plan, &fallback_slots, rendered, parts, group)?;
        (batch.encoded, batch.leases)
    };

    let mut stats = plan.stats;
    let mut entries = Vec::with_capacity(plan.slots.len());
    let mut inserts = Vec::new();
    for (idx, slot) in plan.slots.iter().enumerate() {
        if let Some(entry) = &slot.entry {
            entries.push(entry.clone());
            continue;
        }
        if slot.pending {
            if let Some(entry) = resolved
                .as_ref()
                .and_then(|map| map.get(&idx))
                .and_then(|opt| opt.as_ref())
            {
                stats.hits += 1;
                entries.push(entry.clone());
                continue;
            }
            let fallback = fallbacks
                .remove(&idx)
                .expect("every missed pending slot must be fallback-encoded");
            stats.encoded_bytes += fallback.encoded_bytes;
            if let Some(key) = slot.key {
                stats.misses += 1;
                stats.waited += usize::from(fallback.waited);
                inserts.push((key, fallback.entry.clone()));
            }
            entries.push(fallback.entry);
            continue;
        }
        let units = &fragments[slot.work.clone()];
        for (unit, work) in units.iter().zip(&plan.units[slot.work.clone()]) {
            if !unit.reused {
                stats.encoded_bytes += work.range.len();
            }
        }
        let fragment = Fragment::join(units)?;
        let entry = Arc::new(ChunkEntry {
            ids: fragment.ids,
            media: fragment.media,
            class: slot.chunk.class,
            bytes: slot.chunk.range.len(),
        });
        if let Some(key) = slot.key {
            stats.misses += 1;
            stats.waited += usize::from(units.iter().any(|unit| unit.reused));
            inserts.push((key, entry.clone()));
        }
        entries.push(entry);
    }
    if let Some(store) = parts.store
        && !inserts.is_empty()
    {
        store.put(&inserts);
    }
    concat(rendered, plan, &entries, media, stats)
}

struct PendingBatch {
    lookup: Box<dyn PendingLookup>,
    key_to_slot: Vec<usize>,
}

enum PendingState {
    Inflight(Vec<PendingBatch>),
    Resolved(Arc<ResolvedEntries>),
}

struct FallbackEncoded {
    entry: Arc<ChunkEntry>,
    encoded_bytes: usize,
    waited: bool,
}

struct FallbackBatch {
    encoded: HashMap<usize, FallbackEncoded>,
    leases: Vec<Option<Lease>>,
}

struct Slot {
    chunk: Chunk,
    key: Option<ChunkKey>,
    entry: Option<Arc<ChunkEntry>>,
    pending: bool,
    lease: Option<Lease>,
    work: Range<usize>,
}

struct Unit {
    range: Range<usize>,
    flight: Option<Arc<Flight>>,
}

fn check_cancelled(group: &Group) -> Result<()> {
    if group.is_cancelled() {
        // Inline or already running work observes cooperative cancellation
        // from the group or pool. Task joins preserve submission failures.
        return Err(Error::Cancelled);
    }
    Ok(())
}

fn begin_lookup_slots(
    store: &dyn ChunkStore,
    slots: &mut [Slot],
    pending_batches: &mut Vec<PendingBatch>,
    deadline: Option<std::time::Instant>,
) -> Result<usize> {
    let mut key_to_slot = Vec::new();
    let mut keys = Vec::new();
    for (idx, slot) in slots.iter().enumerate() {
        if slot.entry.is_none()
            && !slot.pending
            && let Some(key) = slot.key
        {
            key_to_slot.push(idx);
            keys.push(key);
        }
    }
    if keys.is_empty() {
        return Ok(0);
    }
    let (items, pending) = store.begin_lookup_until(&keys, deadline);
    if items.len() != keys.len() {
        return Err(Error::Store);
    }
    let mut hits = 0;
    let mut any_pending = false;
    for (&slot_idx, item) in key_to_slot.iter().zip(items) {
        match item {
            LookupItem::Hit(entry) => {
                slots[slot_idx].entry = Some(entry);
                hits += 1;
            }
            LookupItem::Pending => {
                slots[slot_idx].pending = true;
                any_pending = true;
            }
            LookupItem::Miss => {}
        }
    }
    if any_pending {
        let Some(lookup) = pending else {
            return Err(Error::Store);
        };
        pending_batches.push(PendingBatch {
            lookup,
            key_to_slot,
        });
    } else if let Some(lookup) = pending {
        let _ = lookup.finish();
    }
    Ok(hits)
}

type ResolvedEntries = HashMap<usize, Option<Arc<ChunkEntry>>>;

fn resolve_pending(plan: &Plan) -> Option<Arc<ResolvedEntries>> {
    let taken = {
        let mut guard = plan.pending.lock();
        match guard.as_ref() {
            None => return None,
            Some(PendingState::Resolved(map)) => return Some(map.clone()),
            Some(PendingState::Inflight(_)) => guard.take(),
        }
    };
    let Some(PendingState::Inflight(batches)) = taken else {
        return None;
    };
    let mut resolved = HashMap::new();
    for batch in batches {
        for (key_idx, entry) in batch.lookup.finish() {
            if let Some(&slot_idx) = batch.key_to_slot.get(key_idx) {
                resolved.insert(slot_idx, entry);
            }
        }
    }
    let resolved = Arc::new(resolved);
    *plan.pending.lock() = Some(PendingState::Resolved(resolved.clone()));
    Some(resolved)
}

fn encode_fallback_slots(
    plan: &Plan,
    fallback_slots: &[usize],
    rendered: &Rendered,
    parts: &Parts<'_>,
    group: &Group,
) -> Result<FallbackBatch> {
    check_cancelled(group)?;
    let eligible = parts.tokenizer.profile().eligible();
    let leases: Vec<Option<Lease>> = fallback_slots
        .iter()
        .map(|&slot_idx| {
            parts
                .inflight
                .and_then(|inf| plan.slots[slot_idx].key.map(|k| inf.register(k)))
        })
        .collect();
    let fallback_bytes: usize = fallback_slots
        .iter()
        .map(|&idx| plan.slots[idx].chunk.range.len())
        .sum();
    let split = fallback_bytes >= PARALLEL_BYTES;
    let mut units = Vec::new();
    let mut work_ranges = Vec::with_capacity(fallback_slots.len());
    for (i, &slot_idx) in fallback_slots.iter().enumerate() {
        let range = &plan.slots[slot_idx].chunk.range;
        let splits = if eligible && range.len() > WORK_BYTES && (split || leases[i].is_some()) {
            plan.scan.splits(&rendered.text, range.clone(), WORK_BYTES)
        } else {
            Vec::new()
        };
        let first = units.len();
        let mut start = range.start;
        for end in splits.into_iter().chain([range.end]) {
            units.push(Unit {
                range: start..end,
                flight: leases[i]
                    .as_ref()
                    .map(|lease| lease.unit(start - range.start..end - range.start)),
            });
            start = end;
        }
        work_ranges.push(first..units.len());
    }
    let encoded = if split && units.len() > 1 {
        let tokenizer = parts.tokenizer;
        let scan = &plan.scan;
        let results = group.scope(|scope| {
            scope
                .spawn_batch(0..units.len(), |u| {
                    run_unit(&units[u], scan, tokenizer, rendered, group)
                })
                .join()
        })?;
        results.into_iter().collect::<Result<Vec<_>>>()?
    } else {
        units
            .iter()
            .map(|work| run_unit(work, &plan.scan, parts.tokenizer, rendered, group))
            .collect::<Result<Vec<_>>>()?
    };

    let mut out = HashMap::with_capacity(fallback_slots.len());
    for (&slot_idx, work_range) in fallback_slots.iter().zip(work_ranges) {
        let slot = &plan.slots[slot_idx];
        let slice = &encoded[work_range.clone()];
        let mut encoded_bytes = 0;
        for (unit, work) in slice.iter().zip(&units[work_range]) {
            if !unit.reused {
                encoded_bytes += work.range.len();
            }
        }
        let fragment = Fragment::join(slice)?;
        let entry = Arc::new(ChunkEntry {
            ids: fragment.ids,
            media: fragment.media,
            class: slot.chunk.class,
            bytes: slot.chunk.range.len(),
        });
        out.insert(
            slot_idx,
            FallbackEncoded {
                entry,
                encoded_bytes,
                waited: slice.iter().any(|unit| unit.reused),
            },
        );
    }
    Ok(FallbackBatch {
        encoded: out,
        leases,
    })
}

#[derive(Clone, Default)]
pub(crate) struct Fragment {
    ids: Arc<[u32]>,
    media: Arc<[u32]>,
}

impl Fragment {
    fn join(parts: &[Encoded]) -> Result<Self> {
        if let [only] = parts {
            return Ok(only.fragment.clone());
        }
        let mut ids = Vec::with_capacity(parts.iter().map(|part| part.fragment.ids.len()).sum());
        let mut media = Vec::new();
        for part in parts.iter().map(|part| &part.fragment) {
            for &position in part.media.iter() {
                media.push(media_position(ids.len() + position as usize)?);
            }
            ids.extend_from_slice(&part.ids);
        }
        Ok(Self {
            ids: ids.into(),
            media: media.into(),
        })
    }
}

fn media_position(position: usize) -> Result<u32> {
    u32::try_from(position).map_err(|_| Error::Range("media token offset exceeds u32".into()))
}

fn encode_range(
    tokenizer: &Tokenizer,
    rendered: &Rendered,
    scan: &Scan,
    range: Range<usize>,
) -> Result<Fragment> {
    let text = &rendered.text;
    let mut ids = Vec::new();
    let mut media = Vec::new();
    let mut start = range.start;
    for piece in scan.overlapping(range.clone()) {
        if matches!(piece.kind, PieceKind::Text | PieceKind::Special(_)) {
            continue;
        }
        if start < piece.range.start {
            ids.extend(tokenizer.encode(&text[start..piece.range.start])?);
        }
        if piece.kind == PieceKind::Literal {
            ids.extend(tokenizer.encode_plain(&text[piece.range.clone()])?);
        } else {
            media.push(media_position(ids.len())?);
        }
        start = piece.range.end;
    }
    if start < range.end {
        ids.extend(tokenizer.encode(&text[start..range.end])?);
    }
    Ok(Fragment {
        ids: ids.into(),
        media: media.into(),
    })
}

fn concat(
    rendered: &Rendered,
    plan: &Plan,
    entries: &[Arc<ChunkEntry>],
    media: &dyn MediaExpander,
    stats: Stats,
) -> Result<Tokens> {
    let scan = &plan.scan;
    let mut output = Tokens {
        ids: Vec::with_capacity(entries.iter().map(|entry| entry.ids.len()).sum()),
        media: Vec::with_capacity(rendered.media.len()),
        chunks: Vec::with_capacity(plan.slots.len()),
        stats,
    };
    for (slot, entry) in plan.slots.iter().zip(entries) {
        let first = output.ids.len();
        let first_media = output.media.len();
        let mut cursor = 0;
        for piece in scan.overlapping(slot.chunk.range.clone()) {
            let PieceKind::Media(index) = piece.kind else {
                continue;
            };
            let item = rendered.media[index].item;
            let position = *entry
                .media
                .get(output.media.len() - first_media)
                .ok_or(Error::Store)? as usize;
            let before = entry.ids.get(cursor..position).ok_or(Error::Store)?;
            output.ids.extend_from_slice(before);
            let start = output.ids.len();
            media.expand(item, &mut output.ids)?;
            output.media.push(MediaSpan {
                item,
                tokens: start..output.ids.len(),
            });
            cursor = position;
        }
        if entry.bytes != slot.chunk.range.len()
            || entry.media.len() != output.media.len() - first_media
        {
            return Err(Error::Store);
        }
        output.ids.extend_from_slice(&entry.ids[cursor..]);
        output.chunks.push(ChunkSpan {
            key: slot.key,
            class: slot.chunk.class,
            bytes: slot.chunk.range.clone(),
            tokens: first..output.ids.len(),
        });
    }
    Ok(output)
}
