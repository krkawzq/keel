use std::{collections::HashMap, ops::Range, sync::Arc};

use parking_lot::RwLock;

use crate::{PieceKind, Rendered, Scan};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ChunkClass {
    Shared,
    Session,
    Volatile,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chunk {
    pub range: Range<usize>,
    pub class: ChunkClass,
}

pub trait ChunkPolicy: Send + Sync {
    fn chunks(&self, rendered: &Rendered, scan: &Scan, out: &mut Vec<Chunk>);
    fn min_cached_bytes(&self) -> usize;
}

pub struct CutChunks {
    pub min_cached_bytes: usize,
    pub max_chunk_bytes: usize,
    pub target_bytes: usize,
    /// Split the last cacheable segment into sealed chunks and a volatile tail.
    pub open_tail: bool,
}

impl ChunkPolicy for CutChunks {
    fn min_cached_bytes(&self) -> usize {
        self.min_cached_bytes
    }

    fn chunks(&self, rendered: &Rendered, scan: &Scan, out: &mut Vec<Chunk>) {
        let first = out.len();
        let mut emit = |range: Range<usize>, class| {
            if let Some(previous) = out[first..].last_mut()
                && class != ChunkClass::Volatile
                && previous.class == class
                && previous.range.len() < self.min_cached_bytes
                && range.end - previous.range.start <= self.max_chunk_bytes
            {
                previous.range.end = range.end;
            } else {
                out.push(Chunk { range, class });
            }
        };
        let text = &rendered.text;
        let mut start = 0;
        let mut class = ChunkClass::Session;
        let bounds = rendered.cuts.iter().map(|cut| (cut.offset, cut.class));
        for (end, next_class) in bounds.chain([(text.len(), ChunkClass::Session)]) {
            if end > text.len() || end < start {
                continue;
            }
            if self.open_tail && end == text.len() && start < end && class != ChunkClass::Volatile {
                for boundary in scan.open_splits(text, start..end, self.target_bytes) {
                    emit(start..boundary, ChunkClass::Session);
                    start = boundary;
                }
                emit(start..end, ChunkClass::Volatile);
                break;
            }
            let splits = if end - start > self.max_chunk_bytes {
                scan.splits(text, start..end, self.target_bytes)
            } else {
                Vec::new()
            };
            for boundary in splits.into_iter().chain([end]) {
                if start < boundary {
                    emit(start..boundary, class);
                }
                start = boundary;
            }
            class = next_class;
        }
    }
}

pub(crate) fn validated_chunks(
    policy: &dyn ChunkPolicy,
    rendered: &Rendered,
    scan: &Scan,
    eligible: bool,
) -> Vec<Chunk> {
    let end = rendered.text.len();
    if end == 0 {
        return Vec::new();
    }
    let fallback = || {
        vec![Chunk {
            range: 0..end,
            class: ChunkClass::Volatile,
        }]
    };
    if !eligible {
        return fallback();
    }
    let mut chunks = Vec::new();
    policy.chunks(rendered, scan, &mut chunks);
    let mut cursor = 0;
    let covered = chunks.iter().all(|chunk| {
        let valid = chunk.range.start == cursor && !chunk.range.is_empty();
        cursor = chunk.range.end;
        valid
    }) && cursor == end;
    if !covered {
        debug_assert!(covered, "chunk strategy must cover the entire prompt");
        return fallback();
    }
    let mut merged: Vec<Chunk> = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        if let Some(previous) = merged.last_mut()
            && !scan.is_safe_boundary(&rendered.text, chunk.range.start)
        {
            previous.range.end = chunk.range.end;
            previous.class = previous.class.max(chunk.class);
        } else {
            merged.push(chunk);
        }
    }
    merged
}

pub type ChunkKey = [u8; 16];

pub(crate) fn chunk_key(
    fingerprint: ChunkKey,
    rendered: &Rendered,
    scan: &Scan,
    range: Range<usize>,
) -> Option<ChunkKey> {
    let mut hash = blake3::Hasher::new();
    hash.update(&fingerprint);
    hash.update(&(range.len() as u64).to_le_bytes());
    hash.update(rendered.text[range.clone()].as_bytes());
    let pieces = scan.overlapping(range.clone());
    let literals = pieces
        .iter()
        .filter(|piece| piece.kind == PieceKind::Literal);
    hash.update(&u32::try_from(literals.clone().count()).ok()?.to_le_bytes());
    for literal in literals {
        hash.update(
            &u32::try_from(literal.range.start - range.start)
                .ok()?
                .to_le_bytes(),
        );
        hash.update(
            &u32::try_from(literal.range.end - range.start)
                .ok()?
                .to_le_bytes(),
        );
    }
    let media = pieces
        .iter()
        .filter(|piece| matches!(piece.kind, PieceKind::Media(_)));
    hash.update(&u32::try_from(media.clone().count()).ok()?.to_le_bytes());
    for slot in media {
        hash.update(
            &u32::try_from(slot.range.start - range.start)
                .ok()?
                .to_le_bytes(),
        );
        hash.update(&u32::try_from(slot.range.len()).ok()?.to_le_bytes());
    }
    Some(hash.finalize().as_bytes()[..16].try_into().unwrap())
}

#[derive(Clone, Debug)]
pub struct ChunkEntry {
    pub ids: Arc<[u32]>,
    /// Indices into `ids` at which each media slot is inserted.
    pub media: Arc<[u32]>,
    pub class: ChunkClass,
    pub bytes: usize,
}

/// Immediate outcome for one key in a two-phase [`ChunkStore::begin_lookup`].
pub enum LookupItem {
    /// Immediately satisfied from local storage.
    Hit(Arc<ChunkEntry>),
    /// Submitted to asynchronous remote fetch; resolved by [`PendingLookup::finish`].
    Pending,
    /// Definitely absent from the cache; caller can start encoding immediately.
    Miss,
}

/// Wait for remote I/O without moving staging ownership out of the lookup.
/// Callers race this future against the store's absolute deadline.
pub type LookupReady = std::pin::Pin<Box<dyn Future<Output = ()> + Send>>;

/// Handle to in-flight asynchronous lookups initiated by [`ChunkStore::begin_lookup`].
pub trait PendingLookup: Send {
    /// Return a cancellation-safe wait for all outstanding transfers. Stores
    /// with only a synchronous completion path can keep the default.
    fn readiness(&self) -> Option<(std::time::Instant, LookupReady)> {
        None
    }

    /// Stop waiting at the deadline. Implementations offering readiness must
    /// make subsequent finish() nonblocking, even with a virtual timer.
    fn expire(&mut self) {}

    /// Waits for all pending remote fetches and returns `(key_index, Option<ChunkEntry>)`
    /// pairs for the keys that were returned as [`LookupItem::Pending`].
    fn finish(self: Box<Self>) -> Vec<(usize, Option<Arc<ChunkEntry>>)>;
}

pub trait ChunkStore: Send + Sync {
    /// Append one result per key, in input order.
    fn get(&self, keys: &[ChunkKey], out: &mut Vec<Option<Arc<ChunkEntry>>>);
    fn put(&self, entries: &[(ChunkKey, Arc<ChunkEntry>)]);

    /// A single deadline covers both passes, including a late recheck after
    /// registering a shared encoding lease.
    fn lookup_deadline(&self) -> Option<std::time::Instant> {
        None
    }

    fn begin_lookup_until(
        &self,
        keys: &[ChunkKey],
        _deadline: Option<std::time::Instant>,
    ) -> (Vec<LookupItem>, Option<Box<dyn PendingLookup>>) {
        self.begin_lookup(keys)
    }

    /// Begins a two-phase lookup so callers can overlap local miss encoding with
    /// asynchronous remote fetches. Stores without async fetches inherit this default
    /// synchronous fallback.
    fn begin_lookup(&self, keys: &[ChunkKey]) -> (Vec<LookupItem>, Option<Box<dyn PendingLookup>>) {
        let mut found = Vec::with_capacity(keys.len());
        self.get(keys, &mut found);
        let items = found
            .into_iter()
            .map(|entry| match entry {
                Some(entry) => LookupItem::Hit(entry),
                None => LookupItem::Miss,
            })
            .collect();
        (items, None)
    }
}

/// An unbounded store for tests and benchmarks.
#[derive(Default)]
pub struct MapStore(RwLock<HashMap<ChunkKey, Arc<ChunkEntry>>>);

impl ChunkStore for MapStore {
    fn get(&self, keys: &[ChunkKey], out: &mut Vec<Option<Arc<ChunkEntry>>>) {
        let map = self.0.read();
        out.extend(keys.iter().map(|key| map.get(key).cloned()));
    }

    fn put(&self, entries: &[(ChunkKey, Arc<ChunkEntry>)]) {
        let mut map = self.0.write();
        map.extend(entries.iter().map(|(key, entry)| (*key, entry.clone())));
    }
}
