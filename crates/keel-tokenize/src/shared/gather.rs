//! Remote reads share an absolute deadline; transient failures never mutate directory state.
use super::peer::Link;
use super::staging::{StagingLease, StaleReaper};
use super::*;
use keel_transport::Error as TransferError;

#[derive(Default)]
pub(super) struct RemoteState {
    pub(super) mirror: super::mirror::Mirror,
    pub(super) touches: Mutex<Vec<ChunkKey>>,
    pub(super) misses: Mutex<VecDeque<(ChunkKey, Holder)>>,
    pub(super) reaper: StaleReaper,
    pub(super) remote_hits: AtomicU64,
    pub(super) remote_misses: AtomicU64,
    pub(super) remote_skipped_small: AtomicU64,
    pub(super) timeouts: AtomicU64,
    pub(super) unavailable: AtomicU64,
    pub(super) exhausted: AtomicU64,
    pub(super) transport_errors: AtomicU64,
    pub(super) invalid: AtomicU64,
    pub(super) check_failed: AtomicU64,
    pub(super) reused_tokens: AtomicU64,
    pub(super) wait_ns: AtomicU64,
}

impl RemoteState {
    fn fallback(&self, reason: &AtomicU64, n: usize) {
        self.remote_misses.fetch_add(n as u64, Ordering::Relaxed);
        reason.fetch_add(n as u64, Ordering::Relaxed);
    }
    fn stale(&self, holder: &Arc<Holder>, key: ChunkKey) {
        self.fallback(&self.invalid, 1);
        if !self.mirror.forget(&key, holder) {
            return;
        }
        let mut misses = self.misses.lock();
        if misses.len() < REPORT_CAP {
            misses.push_back((key, (**holder).clone()));
        }
    }
}

struct Item {
    indices: Vec<usize>,
    key: ChunkKey,
    location: Arc<Holder>,
}

impl Item {
    fn resolve(self, out: &mut Vec<(usize, Option<Arc<ChunkEntry>>)>, entry: Option<ChunkEntry>) {
        let entry = entry.map(Arc::new);
        out.extend(self.indices.into_iter().map(|idx| (idx, entry.clone())));
    }
}

struct Gather {
    peer: Arc<PeerEntry>,
    link: Arc<Link>,
    items: Vec<Item>,
    staging: StagingLease,
    ticket: Ticket,
}
struct Pending {
    remote: Arc<RemoteState>,
    deadline: Instant,
    gathers: Vec<Gather>,
}

impl PendingLookup for Pending {
    fn readiness(&self) -> Option<(Instant, crate::LookupReady)> {
        // All gathers have been submitted. A single live registration suffices
        // because assembly needs every gather or the common deadline.
        let tickets: Vec<_> = self.gathers.iter().map(|g| g.ticket.clone()).collect();
        let remote = self.remote.clone();
        Some((
            self.deadline,
            Box::pin(async move {
                // Include time until the deadline future wins or the waiter is cancelled.
                struct Elapsed<'a>(&'a AtomicU64, Instant);
                impl Drop for Elapsed<'_> {
                    fn drop(&mut self) {
                        let elapsed = self.1.elapsed().as_nanos() as u64;
                        self.0.fetch_add(elapsed, Ordering::Relaxed);
                    }
                }
                let _elapsed = Elapsed(&remote.wait_ns, Instant::now());
                for ticket in tickets {
                    ticket.ready().await;
                }
            }),
        ))
    }

    fn expire(&mut self) {
        self.deadline = self.deadline.min(Instant::now());
    }

    fn finish(mut self: Box<Self>) -> Vec<(usize, Option<Arc<ChunkEntry>>)> {
        let mut out = Vec::new();
        for mut gather in std::mem::take(&mut self.gathers) {
            let start = Instant::now();
            let remaining = self.deadline.saturating_duration_since(start);
            let done = gather.ticket.try_get().or_else(|| {
                if remaining.is_zero() {
                    return None;
                }
                keel_multithread::blocking(|| {
                    let timeout = self.deadline.saturating_duration_since(Instant::now());
                    gather.ticket.wait_timeout(timeout)
                })
            });
            self.remote
                .wait_ns
                .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
            let Some(done) = done else {
                self.remote.reaper.retire(gather.ticket, gather.staging);
                self.remote
                    .fallback(&self.remote.timeouts, gather.items.len());
                for item in gather.items {
                    item.resolve(&mut out, None);
                }
                continue;
            };
            gather.staging.validated = done.is_ok();
            let transport_ok = matches!(done.status, Status::Ok | Status::Partial);
            if done
                .failed
                .iter()
                .any(|f| matches!(f.error, TransferError::Unsupported(_)))
            {
                gather.peer.mark_unsupported(&gather.link);
            } else if done.failed.iter().any(|f| {
                matches!(
                    f.error,
                    TransferError::Io(_)
                        | TransferError::PeerUnreachable(_)
                        | TransferError::RegistrationInvalid(_)
                )
            }) {
                gather.peer.invalidate(&gather.link);
            }
            let mut failed = done.failed.iter().peekable();
            let mut at = 0;
            for (i, item) in gather.items.into_iter().enumerate() {
                let start = at;
                at += item.location.len as usize;
                while failed.next_if(|f| (f.transfer as usize) < i).is_some() {}
                let error = failed
                    .peek()
                    .filter(|f| f.transfer as usize == i)
                    .map(|f| &f.error);
                if matches!(error, Some(TransferError::StaleRead)) {
                    self.remote.stale(&item.location, item.key);
                    item.resolve(&mut out, None);
                    continue;
                }
                if !transport_ok || error.is_some() {
                    let reason = if done.status == Status::TimedOut
                        || matches!(error, Some(TransferError::TimedOut))
                    {
                        &self.remote.timeouts
                    } else {
                        &self.remote.transport_errors
                    };
                    self.remote.fallback(reason, 1);
                    item.resolve(&mut out, None);
                    continue;
                }
                // SAFETY: each successful transfer initialized its disjoint range;
                // the staging lease keeps its host mapping alive through decode.
                let base = gather.staging.region().host_ptr().unwrap();
                let bytes = unsafe { std::slice::from_raw_parts(base.add(start), at - start) };
                match decode_slot(bytes) {
                    Some((key, entry)) if key == item.key => {
                        self.remote.remote_hits.fetch_add(1, Ordering::Relaxed);
                        self.remote
                            .reused_tokens
                            .fetch_add(entry.ids.len() as u64, Ordering::Relaxed);
                        let mut touches = self.remote.touches.lock();
                        if touches.len() < REPORT_CAP {
                            touches.push(key);
                        }
                        drop(touches);
                        item.resolve(&mut out, Some(entry));
                    }
                    Some(_) => {
                        self.remote.stale(&item.location, item.key);
                        item.resolve(&mut out, None);
                    }
                    None => {
                        self.remote.fallback(&self.remote.check_failed, 1);
                        item.resolve(&mut out, None);
                    }
                }
            }
        }
        out
    }
}
impl Drop for Pending {
    fn drop(&mut self) {
        for gather in self.gathers.drain(..) {
            self.remote.reaper.retire(gather.ticket, gather.staging);
        }
    }
}

impl SharedChunkStore {
    fn submit_gather(
        &self,
        peer: &Arc<PeerEntry>,
        link: &Arc<Link>,
        items: Vec<Item>,
        len: u64,
        deadline: Instant,
        slots: &mut [LookupItem],
    ) -> Option<Gather> {
        if Instant::now() >= deadline {
            self.remote.fallback(&self.remote.timeouts, items.len());
            return None;
        }
        if !self.remote.reaper.ready() {
            self.remote.fallback(&self.remote.exhausted, items.len());
            return None;
        }
        let Some(staging) =
            self.staging
                .acquire(&self.fabric, &peer.info.proc, len, &self.tuning.read().2)
        else {
            self.remote.fallback(&self.remote.exhausted, items.len());
            return None;
        };
        let mut transfers = Vec::with_capacity(items.len());
        let mut at = 0;
        for item in &items {
            let h = &item.location;
            let n = u64::from(h.len);
            transfers.push(Transfer::new(
                Loc::guarded_span(&link.remote, h.offset, n, h.arena_epoch, h.generation),
                Loc::span(staging.region(), at, n),
            ));
            at += n;
        }
        if Instant::now() >= deadline {
            self.remote.fallback(&self.remote.timeouts, items.len());
            return None;
        }
        let batch = Batch::new(vec![Op::remote_copy(link.peer.clone(), transfers)]);
        let ticket = self.fabric.submit(
            batch,
            SubmitOpts {
                deadline: Some(deadline),
                ..Default::default()
            },
        );
        for item in &items {
            for &i in &item.indices {
                slots[i] = LookupItem::Pending;
            }
        }
        Some(Gather {
            peer: peer.clone(),
            link: link.clone(),
            items,
            staging,
            ticket,
        })
    }
}

impl ChunkStore for SharedChunkStore {
    fn get(&self, keys: &[ChunkKey], out: &mut Vec<Option<Arc<ChunkEntry>>>) {
        let start = out.len();
        let (items, pending) = self.begin_lookup(keys);
        out.extend(items.into_iter().map(|item| match item {
            LookupItem::Hit(entry) => Some(entry),
            _ => None,
        }));
        if let Some(pending) = pending {
            for (idx, entry) in pending.finish() {
                out[start + idx] = entry;
            }
        }
    }
    fn lookup_deadline(&self) -> Option<Instant> {
        let now = Instant::now();
        Some(now.checked_add(self.tuning.read().0).unwrap_or(now))
    }
    fn begin_lookup(&self, keys: &[ChunkKey]) -> (Vec<LookupItem>, Option<Box<dyn PendingLookup>>) {
        self.begin_lookup_until(keys, self.lookup_deadline())
    }
    fn begin_lookup_until(
        &self,
        keys: &[ChunkKey],
        deadline: Option<Instant>,
    ) -> (Vec<LookupItem>, Option<Box<dyn PendingLookup>>) {
        let deadline = deadline.or_else(|| self.lookup_deadline()).unwrap();
        let enabled = self.remote_enabled.load(Ordering::Acquire);
        let (_, minimum, limits) = *self.tuning.read();
        let mut slots = Vec::with_capacity(keys.len());
        let mut by_peer: HashMap<String, Vec<Item>> = HashMap::new();
        let mut dedup = HashMap::<ChunkKey, (Arc<Holder>, usize)>::new();
        let mut stale = Vec::new();
        {
            for (i, &key) in keys.iter().enumerate() {
                if let Some(entry) = self.arena.get_entry(&key) {
                    slots.push(LookupItem::Hit(entry));
                    continue;
                }
                slots.push(LookupItem::Miss);
                if !enabled {
                    continue;
                }
                if let Some((holder, pos)) = dedup.get(&key) {
                    by_peer.get_mut(&holder.proc).unwrap()[*pos].indices.push(i);
                    continue;
                }
                let Some(holder) = self.remote.mirror.get(&key) else {
                    continue;
                };
                if holder.proc == self.proc_name {
                    continue;
                }
                let len = holder.len as usize;
                if !(HEADER_BYTES + TRAILER_BYTES..=SLOT_CLASSES[SLOT_CLASSES.len() - 1])
                    .contains(&len)
                {
                    stale.push((key, holder.clone()));
                    continue;
                }
                if len - HEADER_BYTES - TRAILER_BYTES < minimum {
                    self.remote
                        .remote_skipped_small
                        .fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                let group = by_peer.entry(holder.proc.clone()).or_default();
                dedup.insert(key, (holder.clone(), group.len()));
                group.push(Item {
                    indices: vec![i],
                    key,
                    location: holder,
                });
            }
        }
        for (key, h) in stale {
            self.remote.stale(&h, key);
        }
        let mut gathers = Vec::new();
        for (name, items) in by_peer {
            let Some(peer) = self.peers.read().get(&name).cloned() else {
                self.remote.fallback(&self.remote.unavailable, items.len());
                continue;
            };
            if Instant::now() >= deadline {
                self.remote.fallback(&self.remote.timeouts, items.len());
                continue;
            }
            let Some(link) = self.connector.ready(&self.fabric, &peer) else {
                self.remote.fallback(&self.remote.unavailable, items.len());
                continue;
            };
            let mut bytes = 0;
            let mut batch = Vec::new();
            for item in items {
                let h = &item.location;
                let len = u64::from(h.len);
                if peer.info.arena_epoch != h.arena_epoch {
                    self.remote.fallback(&self.remote.unavailable, 1);
                    continue;
                }
                if h.offset
                    .checked_add(len)
                    .is_none_or(|end| end > link.remote.len())
                {
                    self.remote.stale(h, item.key);
                    continue;
                }
                if limits.max_gather_chunks == 0 || len > limits.max_gather_bytes {
                    self.remote.fallback(&self.remote.exhausted, 1);
                    continue;
                }
                if batch.len() >= limits.max_gather_chunks || bytes > limits.max_gather_bytes - len
                {
                    gathers.extend(self.submit_gather(
                        &peer,
                        &link,
                        std::mem::take(&mut batch),
                        bytes,
                        deadline,
                        &mut slots,
                    ));
                    bytes = 0;
                }
                batch.push(item);
                bytes += len;
            }
            if !batch.is_empty() {
                gathers
                    .extend(self.submit_gather(&peer, &link, batch, bytes, deadline, &mut slots));
            }
        }
        if gathers.is_empty() {
            (slots, None)
        } else {
            (
                slots,
                Some(Box::new(Pending {
                    remote: Arc::clone(&self.remote),
                    deadline,
                    gathers,
                })),
            )
        }
    }
    fn put(&self, entries: &[(ChunkKey, Arc<ChunkEntry>)]) {
        for (key, entry) in entries {
            if !self.arena.writable() {
                return;
            }
            if self.arena.is_above_high_watermark() {
                if self.arena.touch(key).is_none() && !self.try_enqueue_spill(*key, entry) {
                    self.arena.put_entry(*key, entry);
                }
            } else if self.arena.put_entry(*key, entry).is_none() {
                self.try_enqueue_spill(*key, entry);
            }
        }
    }
}
