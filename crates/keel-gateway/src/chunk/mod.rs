//! Background directory client. One preprocess endpoint owns the replication cursor
//! and each unacknowledged batch. Tokenization never waits for a directory RPC.
mod replication;
mod spill;

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use keel_link::{Addr, CallId, CallOpts, Endpoint, Incoming, Link, Peer, PeerEvent, Watch};
use keel_router::wire::*;
use keel_tokenize::{Holder, SharedChunkStore, SlotRef};

const REPORT_ITEMS: usize = 2048;

/// Intervals in milliseconds. The poll period is bounded by the reporting heartbeat.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct ChunkSyncConfig {
    pub publish_interval_ms: u32,
    pub heartbeat_interval_ms: u32,
    pub max_batch_entries: usize,
}

impl Default for ChunkSyncConfig {
    fn default() -> Self {
        Self {
            publish_interval_ms: 20,
            heartbeat_interval_ms: 500,
            max_batch_entries: REPORT_ITEMS,
        }
    }
}

impl ChunkSyncConfig {
    fn heartbeat(self) -> Duration {
        Duration::from_millis(self.heartbeat_interval_ms.clamp(1, 10_000) as u64)
    }

    fn publish(self) -> Duration {
        Duration::from_millis(self.publish_interval_ms.max(1) as u64).min(self.heartbeat())
    }

    fn entries(self) -> usize {
        self.max_batch_entries.clamp(2, REPORT_ITEMS)
    }
}

const RPC_TIMEOUT: Duration = Duration::from_secs(2);
const RETRY: Duration = Duration::from_millis(100);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Register,
    Snapshot {
        base: Option<u64>,
        after: Option<ChunkKey>,
    },
    Inventory {
        after: Option<ChunkKey>,
    },
    Live,
    Fenced,
}

/// The node seals directory reports with None and resumes them with the chosen router.
pub type ChunkMigrationControl = Box<dyn Fn(Option<Addr>) -> Result<(), String> + Send>;

struct DirectoryRoute {
    router: Addr,
    paused: bool,
    resumed: bool,
    flight: Option<CallId>,
    cancelled: Option<CallId>,
    watched: Peer,
}

pub struct ChunkController {
    route: Arc<parking_lot::Mutex<DirectoryRoute>>,
    sync: ChunkSyncConfig,
    live_sync: Option<Arc<parking_lot::RwLock<ChunkSyncConfig>>>,
    next_publish: Instant,
    link: Link,
    store: Arc<SharedChunkStore>,
    hello: ChunkRegisterReq,
    identity: WorkerIdentity,
    mode: ChunkMode,
    drain_epoch: u64,
    phase: Phase,
    ready: bool,
    peers: HashMap<WorkerIdentity, ChunkWorkerInfo>,
    names: HashMap<String, WorkerIdentity>,
    applied: u64,
    notified: u64,
    ack: u64,
    frozen: Option<ChunkSyncRequest>,
    next_sync: Instant,
    next_poll: Instant,
    failures: u32,
    counters: ChunkCounters,
    spills: spill::Transfers,
    promotions: VecDeque<(ChunkMutation, keel_tokenize::MigrationHold)>,
    frozen_holds: Vec<keel_tokenize::MigrationHold>,
}

fn opts(now: Instant) -> CallOpts {
    CallOpts {
        deadline: Some(now + RPC_TIMEOUT),
        ..CallOpts::default()
    }
}

impl ChunkController {
    pub fn new(
        link: Link,
        router: Addr,
        ep: &Endpoint,
        link_addr: Option<String>,
        store: Arc<SharedChunkStore>,
    ) -> Self {
        let info = store.peer_info();
        let hello = ChunkRegisterReq {
            arena_epoch: store.arena_epoch(),
            peer: ChunkPeerWire {
                proc_name: info.proc,
                ep_name: ep.name().to_owned(),
                link_addr,
                fabric_addr: info.fabric_addr,
                arena_desc: info.arena,
                capacity_bytes: store.arena().capacity_bytes(),
                free_bytes: store.free_bytes(),
            },
        };
        store.set_remote_enabled(false);
        if router.peer != Peer::LOCAL {
            ep.watch(Watch::Peer(router.peer));
        }
        let now = Instant::now();
        Self {
            route: Arc::new(parking_lot::Mutex::new(DirectoryRoute {
                router,
                paused: false,
                resumed: false,
                flight: None,
                cancelled: None,
                watched: router.peer,
            })),
            sync: Default::default(),
            live_sync: None,
            next_publish: now,
            link,
            store,
            hello,
            identity: WorkerIdentity::default(),
            mode: ChunkMode::Active,
            drain_epoch: 0,
            phase: Phase::Register,
            ready: false,
            peers: HashMap::new(),
            names: HashMap::new(),
            applied: 0,
            notified: 0,
            ack: 0,
            frozen: None,
            next_sync: now,
            next_poll: now,
            failures: 0,
            counters: ChunkCounters::default(),
            spills: spill::Transfers::default(),
            promotions: VecDeque::new(),
            frozen_holds: Vec::new(),
        }
    }

    pub(crate) fn live_sync(&mut self) -> Arc<parking_lot::RwLock<ChunkSyncConfig>> {
        self.live_sync
            .get_or_insert_with(|| Arc::new(parking_lot::RwLock::new(self.sync)))
            .clone()
    }

    pub fn with_sync_config(mut self, sync: ChunkSyncConfig) -> Self {
        self.sync = sync;
        self
    }

    pub fn is_ready(&self) -> bool {
        self.ready
    }
    pub fn deadline(&self) -> Instant {
        self.next_poll
    }

    /// Keep the frozen batch and its slot holds until the chosen writer
    /// confirms the report sequence. Peer-to-peer spills finish independently.
    pub fn migration_control(&self) -> ChunkMigrationControl {
        let route = Arc::downgrade(&self.route);
        let link = self.link.clone();
        Box::new(move |target| {
            let route = route.upgrade().ok_or("retired chunk controller")?;
            let mut route = route.lock();
            let Some(router) = target else {
                route.paused = true;
                if let Some(call) = route.flight.take() {
                    route.cancelled = Some(call);
                }
                return Ok(());
            };
            if !route.paused {
                return if router == route.router {
                    Ok(())
                } else {
                    Err("chunk reports still active".into())
                };
            }
            if router.peer != Peer::LOCAL && link.session(router.peer).is_none() {
                return Err("chunk router has no live session".into());
            }
            route.router = router;
            route.paused = false;
            route.resumed = true;
            Ok(())
        })
    }

    pub fn unregister(&mut self, ep: &Endpoint) {
        let route = self.route.lock();
        if !route.paused && self.identity.worker_id != 0 && self.phase != Phase::Fenced {
            let _ = ep.call(
                route.router,
                &CHUNK_UNREGISTER,
                self.identity,
                opts(Instant::now()),
            );
        }
        drop(route);
        self.reset(ep, Phase::Fenced);
    }

    fn reset(&mut self, ep: &Endpoint, phase: Phase) {
        let route = self.route.clone();
        self.reset_locked(ep, phase, &mut route.lock());
    }

    fn reset_locked(&mut self, ep: &Endpoint, phase: Phase, route: &mut DirectoryRoute) {
        self.set_ready(false);
        if let Some(id) = route.flight.take() {
            ep.cancel(id);
        }
        self.phase = phase;
        self.next_sync = Instant::now();
        self.frozen = None;
        self.notified = 0;
        self.spills.reset(ep, &self.store);
        self.promotions.clear();
        self.frozen_holds.clear();
        if phase == Phase::Fenced {
            self.store.set_writable(false);
        }
    }

    fn set_ready(&mut self, ready: bool) {
        self.ready = ready;
        self.store.set_remote_enabled(ready);
    }

    pub fn consume(&self, event: &Incoming) -> bool {
        match event {
            Incoming::Request(req) => req.method() == CHUNK_SPILL_RPC.id(),
            Incoming::Message(m) => m.method() == CHUNK_NOTIFY.id(),
            Incoming::Reply { call, .. } => {
                Some(*call) == self.route.lock().flight || self.spills.contains(*call)
            }
            Incoming::Peer(PeerEvent::Down { peer, .. } | PeerEvent::Up { peer, .. }) => {
                *peer == self.route.lock().router.peer
            }
            _ => false,
        }
    }

    pub fn receive(&mut self, ep: &Endpoint, event: Incoming) {
        match event {
            Incoming::Peer(PeerEvent::Down { peer, session, .. }) => {
                // A queued disconnect must not consume a frozen batch after the seal.
                let route = self.route.clone();
                let mut route = route.lock();
                if peer == route.router.peer
                    && !route.paused
                    && self.phase != Phase::Fenced
                    && self.link.session(peer).is_none_or(|s| s.0 == session)
                {
                    self.reset_locked(ep, Phase::Register, &mut route);
                }
            }
            Incoming::Peer(PeerEvent::Up { .. }) if self.phase == Phase::Register => {
                self.next_sync = Instant::now();
            }
            Incoming::Message(m) if m.from() == self.route.lock().router => {
                if let Ok(note) = m.take(&CHUNK_NOTIFY)
                    && note.router_epoch == self.identity.router_epoch
                {
                    self.notified = self.notified.max(note.revision);
                    if self.notified > self.applied && self.failures == 0 {
                        self.next_sync = Instant::now();
                    }
                }
            }
            Incoming::Request(req) => self.accept_spills(req),
            Incoming::Reply { call, result }
                if self.route.lock().flight.take_if(|id| *id == call).is_some() =>
            {
                match result.and_then(|body| self.apply_reply(ep, body)) {
                    Ok(()) => self.failures = 0,
                    Err(_) => self.retry(),
                }
            }
            Incoming::Reply { call, result } => {
                self.complete_spill(
                    call,
                    result.ok().and_then(|b| b.take(&CHUNK_SPILL_RPC).ok()),
                );
            }
            _ => {}
        }
    }

    fn retry(&mut self) {
        self.counters.report_retries += 1;
        self.failures = self.failures.saturating_add(1);
        self.next_sync = Instant::now() + RETRY * (1 << self.failures.min(4));
        if self.failures >= 3 {
            self.set_ready(false);
        }
    }

    pub fn drive(&mut self, ep: &Endpoint, now: Instant) {
        if let Some(live) = &self.live_sync {
            let sync = *live.read();
            if self.sync != sync {
                self.sync = sync;
                self.next_publish = now;
                self.next_sync = now;
            }
        }
        self.next_poll = now + self.sync.publish();
        if self.phase == Phase::Fenced {
            self.next_poll = now + self.sync.heartbeat();
            return;
        }
        if self.ready && self.mode == ChunkMode::Active {
            self.flush_spills(ep, now);
        }
        let route = self.route.clone();
        let mut route = route.lock();
        if let Some(call) = route.cancelled.take() {
            ep.cancel(call);
        }
        if route.watched != route.router.peer {
            if route.router.peer != Peer::LOCAL {
                ep.watch(Watch::Peer(route.router.peer));
            }
            if route.watched != Peer::LOCAL {
                ep.unwatch(Watch::Peer(route.watched));
            }
            route.watched = route.router.peer;
        }
        if route.paused || route.flight.is_some() {
            return;
        }
        if std::mem::take(&mut route.resumed) {
            self.next_sync = now;
        }
        if now < self.next_sync
            && (self.failures != 0
                || self.phase != Phase::Live
                || (self.promotions.is_empty()
                    && (self.store.pending_count() == 0
                        || (now < self.next_publish
                            && self.store.pending_count() < self.sync.entries() / 2))))
        {
            return;
        }
        let result = match self.phase {
            Phase::Register => {
                ep.call(route.router, &CHUNK_REGISTER, self.hello.clone(), opts(now))
            }
            Phase::Snapshot { base, after } => ep.call(
                route.router,
                &CHUNK_SNAPSHOT,
                ChunkSnapshotReq {
                    identity: self.identity,
                    base_revision: base,
                    after,
                },
                opts(now),
            ),
            Phase::Inventory { .. } | Phase::Live => {
                if self.frozen.is_none() {
                    self.next_publish = now + self.sync.publish();
                    self.frozen = Some(self.prepare());
                }
                ep.call(
                    route.router,
                    &CHUNK_SYNC,
                    self.frozen.as_ref().unwrap().clone(),
                    opts(now),
                )
            }
            Phase::Fenced => unreachable!(),
        };
        match result {
            Ok(id) => route.flight = Some(id),
            Err(_) => self.retry(),
        }
    }

    fn capacity(&self) -> ChunkCapacity {
        let cap = self.store.capacity();
        ChunkCapacity {
            free_bytes: cap.available_bytes,
            live_bytes: cap.live_bytes,
            quarantined_bytes: cap.quarantined_bytes,
            free_slots: cap.free_slots,
            free_slabs: cap.free_slabs,
            spill_reserved_bytes: cap.spill_reserved_bytes,
            accepting_spill: self.ready && self.mode == ChunkMode::Active && cap.accepting_spill,
        }
    }

    fn stats(&self) -> ChunkCounters {
        let s = self.store.stats();
        ChunkCounters {
            local_hits: s.arena.hits,
            local_misses: s.arena.misses,
            remote_hits: s.remote_hits,
            remote_misses: s.remote_misses,
            remote_timeouts: s.remote_timeouts,
            remote_skipped: s.remote_skipped_small,
            remote_unavailable: s.remote_unavailable,
            remote_exhausted: s.remote_exhausted,
            remote_transport_errors: s.remote_transport_errors,
            remote_invalid: s.remote_invalid,
            remote_check_failed: s.remote_check_failed,
            remote_reused_tokens: s.remote_reused_tokens,
            remote_wait_ns: s.remote_wait_ns,
            journal_overflows: s.journal_overflows,
            staging_inflight_bytes: s.staging_inflight_bytes,
            staging_retired_bytes: s.staging_retired_bytes,
            report_pending_bytes: s.pending_report_bytes,
            spill_pending_bytes: s.spill_pending_bytes,
            ..self.counters.clone()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_link::{EpId, LinkConfig};
    use keel_transport::{Fabric, FabricConfig};

    #[test]
    fn migration_replays_only_the_frozen_report_to_the_chosen_router() {
        let link = Link::new(LinkConfig {
            name: "worker".into(),
            ..Default::default()
        })
        .unwrap();
        let mut old = link.endpoint("old", Default::default()).unwrap();
        let mut new = link.endpoint("new", Default::default()).unwrap();
        let mut worker = link.endpoint("pp", Default::default()).unwrap();
        let fabric = Fabric::new(FabricConfig {
            name: "worker".into(),
            cuda: None,
            rdma: None,
            ..Default::default()
        })
        .unwrap();
        let store = Arc::new(
            SharedChunkStore::new(
                fabric,
                "worker".into(),
                "unix:test".into(),
                16 << 20,
                Duration::from_millis(500),
            )
            .unwrap(),
        );
        let mut controller = ChunkController::new(link.clone(), old.addr(), &worker, None, store);
        controller.phase = Phase::Live;
        controller.ack = 7;
        controller.applied = 11;
        controller.identity = WorkerIdentity {
            router_epoch: 5,
            worker_id: 4,
            arena_epoch: 10,
        };
        let switch = controller.migration_control();
        controller.drive(&worker, Instant::now());
        let Some(Incoming::Request(request)) = old.poll() else {
            panic!("missing old report")
        };
        let (first, reply) = request.take(&CHUNK_SYNC).unwrap();
        assert!(switch(Some(new.addr())).is_err());
        switch(None).unwrap();
        let _ = reply.reply(ChunkSyncReply {
            action: SyncAction::Fenced,
            ..Default::default()
        });
        while let Some(event) = worker.poll() {
            if controller.consume(&event) {
                controller.receive(&worker, event);
            }
        }
        controller.drive(&worker, Instant::now());
        assert!(old.poll().is_none());
        assert!(
            switch(Some(Addr {
                peer: link.peer("absent"),
                ep: EpId::of("router")
            }))
            .is_err()
        );
        switch(Some(new.addr())).unwrap();
        controller.drive(&worker, Instant::now());
        let Some(Incoming::Request(request)) = new.poll() else {
            panic!("missing replay")
        };
        let (replay, reply) = request.take(&CHUNK_SYNC).unwrap();
        assert_eq!(first, replay);
        assert_eq!(replay.report_seq, 8);
        reply
            .reply(ChunkSyncReply {
                router_epoch: 5,
                from_revision: 11,
                to_revision: 11,
                ack_report_seq: 8,
                ..Default::default()
            })
            .unwrap();
        while let Some(event) = worker.poll() {
            if controller.consume(&event) {
                controller.receive(&worker, event);
            }
        }
        assert_eq!(controller.ack, 8);
        assert!(controller.frozen.is_none());
        assert!(controller.is_ready());
        switch(None).unwrap();
        switch(Some(new.addr())).unwrap();
        controller.drive(&worker, Instant::now());
        let Some(Incoming::Request(request)) = new.poll() else {
            panic!("missing resumed report")
        };
        assert_eq!(request.take(&CHUNK_SYNC).unwrap().0.report_seq, 9);
    }
}
