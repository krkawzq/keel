//! Spills are opportunistic. An evacuation is only committed by the router
//! after the receiving worker publishes the new slot with the old location.
use super::*;
use keel_link::{DialSpec, EpId, Request, Retry};
use keel_tokenize::{CapacityReport, ChunkClass, ChunkEntry};

const MAX_CALLS: usize = 8;
const MAX_ITEMS: usize = 64;
const PAGE_BYTES: u64 = 4 << 20;
const MAX_PROMOTIONS: usize = 4096;

struct Flight {
    id: u64,
    target: WorkerIdentity,
    name: String,
    reserved: u64,
    count: usize,
}

impl Flight {
    fn release(&self, store: &SharedChunkStore) {
        if self.reserved != 0 {
            store.finish_spill(&self.name, self.target.arena_epoch, self.reserved);
        }
    }
}

#[derive(Default)]
pub(super) struct Transfers {
    next: u64,
    waiting: VecDeque<(Instant, keel_tokenize::ChunkSpill)>,
    calls: HashMap<CallId, Flight>,
    cooldown: HashMap<WorkerIdentity, Instant>,
    dialed: HashMap<WorkerIdentity, String>,
}

impl Transfers {
    pub(super) fn contains(&self, call: CallId) -> bool {
        self.calls.contains_key(&call)
    }

    pub(super) fn reset(&mut self, ep: &Endpoint, store: &SharedChunkStore) {
        for (id, flight) in self.calls.drain() {
            ep.cancel(id);
            flight.release(store);
        }
        self.release_waiting(store);
        self.cooldown.clear();
        self.dialed.clear();
    }

    pub(super) fn release_waiting(&mut self, store: &SharedChunkStore) {
        for (_, s) in self.waiting.drain(..) {
            store.finish_spill(&s.target_proc, s.target_epoch, s.reserved_bytes);
        }
    }

    pub(super) fn forget(&mut self, w: WorkerIdentity) {
        self.cooldown.remove(&w);
        self.dialed.remove(&w);
    }
}

fn encode(key: ChunkKey, entry: &ChunkEntry) -> ChunkSpillMsg {
    ChunkSpillMsg {
        key,
        ids: entry.ids.to_vec(),
        media: entry.media.to_vec(),
        class: match entry.class {
            ChunkClass::Shared => 0,
            ChunkClass::Session => 1,
            ChunkClass::Volatile => 2,
        },
        bytes: entry.bytes as u64,
    }
}

fn decode(msg: ChunkSpillMsg) -> Option<ChunkEntry> {
    let class = match msg.class {
        0 => ChunkClass::Shared,
        1 => ChunkClass::Session,
        2 => ChunkClass::Volatile,
        _ => return None,
    };
    if msg.media.windows(2).any(|w| w[0] > w[1])
        || msg.media.iter().any(|&i| i as usize > msg.ids.len())
    {
        return None;
    }
    Some(ChunkEntry {
        ids: msg.ids.into(),
        media: msg.media.into(),
        class,
        bytes: msg.bytes.try_into().ok()?,
    })
}

pub(super) fn update_capacity(store: &SharedChunkStore, peer: &ChunkWorkerInfo) {
    let cap = &peer.capacity;
    store.update_peer_capacity(
        &peer.peer.proc_name,
        peer.identity.arena_epoch,
        CapacityReport {
            total_bytes: peer.peer.capacity_bytes,
            live_bytes: cap.live_bytes,
            quarantined_bytes: cap.quarantined_bytes,
            available_bytes: cap.free_bytes,
            free_slots: cap.free_slots,
            free_slabs: cap.free_slabs,
            spill_reserved_bytes: cap.spill_reserved_bytes,
            accepting_spill: peer.mode == ChunkMode::Active && cap.accepting_spill,
        },
    );
}

impl ChunkController {
    pub(super) fn accept_spills(&mut self, request: Request) {
        let from = request.from();
        if from.peer != Peer::LOCAL
            && (request.source_session().is_none()
                || request.source_session() != self.link.session(from.peer))
        {
            request.reject(keel_link::RejectReason::Dropped);
            return;
        }
        let Ok((req, responder)) = request.take(&CHUNK_SPILL_RPC) else {
            return;
        };
        let authorized = self.ready
            && self.mode == ChunkMode::Active
            && self.identity == req.target
            && self.peers.get(&req.source).is_some_and(|p| {
                from.ep == EpId::of(&p.peer.ep_name)
                    && from.peer == self.link.peer(&p.peer.proc_name)
                    && if req.drain_epoch == 0 {
                        p.mode == ChunkMode::Active
                    } else {
                        p.mode == ChunkMode::Draining
                    }
            });
        let mut reply = ChunkSpillReply {
            batch_id: req.batch_id,
            ..Default::default()
        };
        let mut left = PAGE_BYTES;
        for (i, (msg, expected)) in req.entries.into_iter().enumerate() {
            let key = msg.key;
            let size = (msg.ids.len() + msg.media.len()) as u64 * 4 + 48;
            let accepted = authorized && i < MAX_ITEMS && size <= left && {
                left -= size;
                decode(msg).is_some_and(|entry| {
                    if let Some(loc) = expected {
                        if loc.worker != req.source
                            || req.drain_epoch == 0
                            || self.promotions.len() >= MAX_PROMOTIONS
                            || self.store.holder(&key).and_then(|h| self.location(&h)) != Some(loc)
                        {
                            return false;
                        }
                        let Some((slot, hold)) = self.store.accept_migration_held(key, &entry)
                        else {
                            return false;
                        };
                        self.promotions.push_back((
                            replication::publish(key, slot, Some(loc), req.drain_epoch),
                            hold,
                        ));
                        true
                    } else {
                        req.drain_epoch == 0 && self.store.accept_spill(key, &entry)
                    }
                })
            };
            if accepted {
                reply.accepted.push(key)
            } else {
                reply.rejected.push(key)
            }
        }
        reply.capacity = self.capacity();
        let _ = responder.reply(reply);
    }

    pub(super) fn complete_spill(&mut self, id: CallId, reply: Option<ChunkSpillReply>) {
        let Some(flight) = self.spills.calls.remove(&id) else {
            return;
        };
        flight.release(&self.store);
        let mut accepted = 0;
        if let Some(reply) = reply.filter(|r| r.batch_id == flight.id) {
            accepted = reply.accepted.len().min(flight.count);
            if let Some(peer) = self.peers.get_mut(&flight.target) {
                peer.capacity = reply.capacity;
                update_capacity(&self.store, peer);
            }
        }
        self.counters.spill_accepted += accepted as u64;
        self.counters.spill_rejected += (flight.count - accepted) as u64;
        if accepted < flight.count {
            self.spills
                .cooldown
                .insert(flight.target, Instant::now() + RETRY);
            if flight.reserved == 0 {
                self.counters.migration_retries += 1;
            }
        }
    }

    fn route(&mut self, target: WorkerIdentity) -> Option<Addr> {
        let worker = self.peers.get(&target)?;
        if worker.mode != ChunkMode::Active {
            return None;
        }
        let info = &worker.peer;
        let peer = self.link.peer(&info.proc_name);
        if peer != Peer::LOCAL && self.link.session(peer).is_none() {
            let address = info.link_addr.as_ref()?;
            if self.spills.dialed.get(&target) != Some(address) {
                self.link
                    .dial(DialSpec {
                        name: info.proc_name.clone(),
                        addr: address.parse().ok()?,
                        retry: Retry::Backoff {
                            initial: RETRY,
                            max: Duration::from_secs(2),
                            attempts: None,
                        },
                    })
                    .ok()?;
                self.spills.dialed.insert(target, address.clone());
            }
            return None;
        }
        Some(Addr {
            peer,
            ep: EpId::of(&info.ep_name),
        })
    }

    fn send_spill(
        &mut self,
        ep: &Endpoint,
        target: WorkerIdentity,
        entries: Vec<(ChunkSpillMsg, Option<ChunkLocation>)>,
        reserved: u64,
        now: Instant,
    ) {
        let Some(worker) = self.peers.get(&target) else {
            return;
        };
        self.spills.next += 1;
        let flight = Flight {
            id: self.spills.next,
            target,
            name: worker.peer.proc_name.clone(),
            reserved,
            count: entries.len(),
        };
        let msg = ChunkSpillRequest {
            source: self.identity,
            target,
            batch_id: flight.id,
            entries,
            drain_epoch: if reserved == 0 { self.drain_epoch } else { 0 },
        };
        if self.spills.calls.len() < MAX_CALLS
            && let Some(addr) = self.route(target)
            && let Ok(id) = ep.call(addr, &CHUNK_SPILL_RPC, msg, opts(now))
        {
            self.spills.calls.insert(id, flight);
        } else {
            flight.release(&self.store);
            self.counters.spill_rejected += flight.count as u64;
            self.spills.cooldown.insert(target, now + RETRY);
            if reserved == 0 {
                self.counters.migration_retries += 1;
            }
        }
    }

    pub(super) fn flush_spills(&mut self, ep: &Endpoint, now: Instant) {
        if self.spills.calls.len() >= MAX_CALLS {
            return;
        }
        let mut groups = HashMap::new();
        let mut total = 0;
        // A first dial is asynchronous. Keep the same capacity reservation while
        // waiting for the route, without growing an additional payload queue.
        let mut pending = std::mem::take(&mut self.spills.waiting);
        pending.extend(
            self.store
                .drain_spill_batch(MAX_ITEMS - pending.len())
                .into_iter()
                .map(|spill| (now + RPC_TIMEOUT, spill)),
        );
        for (until, spill) in pending {
            let Some(&target) = self
                .names
                .get(&spill.target_proc)
                .filter(|p| p.arena_epoch == spill.target_epoch)
            else {
                self.store.finish_spill(
                    &spill.target_proc,
                    spill.target_epoch,
                    spill.reserved_bytes,
                );
                continue;
            };
            if until <= now {
                self.store.finish_spill(
                    &spill.target_proc,
                    spill.target_epoch,
                    spill.reserved_bytes,
                );
                self.counters.spill_rejected += 1;
                continue;
            }
            if total + spill.reserved_bytes > PAGE_BYTES
                || self.spills.cooldown.get(&target).is_some_and(|t| *t > now)
                || self.route(target).is_none()
                || (!groups.contains_key(&target)
                    && groups.len() + self.spills.calls.len() >= MAX_CALLS)
            {
                self.spills.waiting.push_back((until, spill));
                continue;
            }
            let (entries, bytes) = groups.entry(target).or_insert((Vec::new(), 0u64));
            entries.push((encode(spill.key, &spill.entry), None));
            *bytes += spill.reserved_bytes;
            total += spill.reserved_bytes;
        }
        for (target, (entries, bytes)) in groups {
            self.send_spill(ep, target, entries, bytes, now);
        }
    }

    pub(super) fn migrate(
        &mut self,
        ep: &Endpoint,
        items: Vec<(ChunkKey, ChunkLocation)>,
        now: Instant,
    ) {
        if items.is_empty() || !self.spills.calls.is_empty() {
            return;
        }
        let Some(target) = self
            .peers
            .values()
            .filter(|p| {
                p.identity != self.identity
                    && p.mode == ChunkMode::Active
                    && p.capacity.accepting_spill
                    && self
                        .spills
                        .cooldown
                        .get(&p.identity)
                        .is_none_or(|t| *t <= now)
            })
            .max_by_key(|p| p.capacity.free_bytes)
            .map(|p| p.identity)
        else {
            self.counters.migration_retries += 1;
            return;
        };
        if self.route(target).is_none() {
            self.counters.migration_retries += 1;
            self.spills.cooldown.insert(target, now + RETRY);
            return;
        }
        let mut entries = Vec::new();
        let mut left = PAGE_BYTES;
        for (key, loc) in items.into_iter().take(MAX_ITEMS) {
            if loc.worker != self.identity || u64::from(loc.len) > left {
                continue;
            }
            let Some(entry) = self.store.read_resident(key, loc.generation) else {
                self.inventory();
                return;
            };
            left -= u64::from(loc.len);
            entries.push((encode(key, &entry), Some(loc)));
        }
        if !entries.is_empty() {
            self.send_spill(ep, target, entries, 0, now);
        }
    }
}
