//! Peer I/O prepares catalog transactions. Only the node loop publishes
//! mappings and admits work, so losing a session can discard every result.
use super::*;
use keel_router::wire::ReservedFrontierTarget;
use std::net::SocketAddr;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread::{Builder, JoinHandle};

const MAX_WORKERS: usize = 64;
const MAX_PENDING: usize = 1024;

#[derive(Default)]
pub(super) struct PreconnectWorker {
    active: HashMap<SocketAddr, JoinHandle<()>>,
}

impl PreconnectWorker {
    pub(super) fn enqueue(&mut self, fabric: &Arc<Fabric>, addr: SocketAddr) {
        self.active.retain(|_, h| !h.is_finished());
        if self.active.contains_key(&addr) {
            return;
        }
        let dropped = || {
            keel_observability::Event::new("node", "node.fabric_preconnect_dropped")
                .text("peer", &addr.to_string())
                .warn()
        };
        if self.active.len() >= MAX_WORKERS {
            dropped().label("reason", "queue_full").emit();
            return;
        }
        let fabric = fabric.clone();
        match Builder::new().name("keel-peer-warm".into()).spawn(move || {
            let started = Instant::now();
            let result = fabric
                .connect_timeout(&keel_transport::PeerAddr::Tcp(addr), Duration::from_secs(2));
            let event = keel_observability::Event::new("node", "node.fabric_preconnect")
                .duration("duration_us", started.elapsed())
                .flag("ok", result.is_ok());
            match result {
                Ok(_) => event.emit(),
                Err(err) => event.text("error", &err.to_string()).warn().emit(),
            }
        }) {
            Ok(handle) => {
                self.active.insert(addr, handle);
            }
            Err(err) => dropped()
                .label("reason", "spawn_failed")
                .text("error", &err.to_string())
                .emit(),
        }
    }

    pub(super) fn shutdown(&mut self) {
        for (_, handle) in self.active.drain() {
            let _ = handle.join();
        }
    }
}

pub(super) enum Command {
    Announcement(Vec<RegionExport>, Vec<(NodeId, String)>),
    Prefill(Box<RunPrefillCmd>),
    Prepare(Box<PrepareDecodeCmd>, Instant),
    Decode(Box<StartDecodeCmd>),
    Bind(Box<BindDecodeTargetCmd>),
    Reclaim(Box<ReclaimMoveCmd>),
    Offload(Box<OffloadHandoffCmd>),
    Capture(Box<PendingFrontierCapture>, Box<ReservedFrontierTarget>),
}

impl Command {
    fn exports(&self) -> &[RegionExport] {
        match self {
            Self::Announcement(exports, _) => exports,
            Self::Prefill(c) => &c.region_exports,
            Self::Prepare(c, _) => &c.region_exports,
            Self::Decode(c) => &c.region_exports,
            Self::Bind(c) => &c.region_exports,
            Self::Reclaim(c) => &c.region_exports,
            Self::Offload(c) => &c.region_exports,
            Self::Capture(_, t) => &t.region_exports,
        }
    }

    fn peers(&self) -> Vec<(u32, String)> {
        let peers = match self {
            Self::Announcement(_, peers) => peers,
            Self::Prefill(c) => &c.peer_addrs,
            Self::Prepare(c, _) => &c.peer_addrs,
            Self::Decode(c) => &c.peer_addrs,
            Self::Bind(c) => &c.peer_addrs,
            Self::Reclaim(c) => &c.peer_addrs,
            Self::Offload(c) => &c.peer_addrs,
            Self::Capture(_, t) => {
                return t
                    .peer_addr
                    .iter()
                    .map(|addr| (t.dst_node.0, addr.clone()))
                    .collect();
            }
        };
        peers.iter().map(|(n, a)| (n.0, a.clone())).collect()
    }

    fn request(&self) -> Option<(ReqId, ReplicaId)> {
        match self {
            Self::Prefill(c) => Some((c.job.req_id, c.replica_id)),
            Self::Prepare(c, _) => Some((c.job.req_id, c.replica_id)),
            Self::Decode(c) => Some((c.job.req_id, c.replica_id)),
            Self::Bind(c) => Some((c.req_id, c.replica_id)),
            Self::Capture(c, _) => Some((c.req_id, c.replica_id)),
            _ => None,
        }
    }

    // Keep new grants behind the same mapping boundary as replica admission.
    // Cancellation, transfer completions and unrelated replicas must progress.
    fn waits_for_extent(&self, node: &NodeMaster) -> bool {
        let replica = match self {
            Self::Prepare(c, _) => c.replica_id,
            Self::Decode(c) => c.replica_id,
            Self::Prefill(c) => c.replica_id,
            _ => return false,
        };
        node.replicas
            .get(&replica)
            .is_some_and(|r| r.replica.kv_pool().extent_mutating())
    }

    // The router may omit previously announced descriptors. Later grants can name
    // a region without carrying its descriptor, including on the write side.
    fn references(&self, mut matches: impl FnMut(RouterRegionId) -> bool) -> bool {
        let copy = |c: &SlotCopy| matches(c.src.region) || matches(c.dst.region);
        match self {
            Self::Announcement(..) => false,
            Self::Prefill(c) => c.loads.iter().chain(&c.optional_frontier_loads).any(copy),
            Self::Prepare(c, _) => c.loads.iter().any(copy),
            Self::Decode(c) => c.loads.iter().chain(&c.handoff_loads).any(copy),
            Self::Reclaim(c) => c.copies.iter().any(copy),
            Self::Offload(c) => c.copies.iter().any(copy),
            Self::Bind(c) => c
                .page_tables
                .iter()
                .flat_map(|(_, table)| table)
                .chain(
                    c.tail_slots
                        .iter()
                        .chain(&c.state_slots)
                        .map(|(_, slot)| slot),
                )
                .any(|slot| matches(slot.region)),
            Self::Capture(_, t) => t.dst_regions.iter().any(|(_, id)| matches(*id)),
        }
    }

    fn optional(&self) -> HashSet<RouterRegionId> {
        let Self::Prefill(c) = self else {
            return HashSet::new();
        };
        c.optional_frontier_loads
            .iter()
            .map(|copy| copy.src.region)
            .filter(|rid| !c.loads.iter().any(|load| load.src.region == *rid))
            .collect()
    }

    fn resume(
        self,
        node: &mut NodeMaster,
        result: Result<(), CatalogError>,
        optional_failed: bool,
    ) {
        match self {
            Self::Announcement(..) => {}
            Self::Prefill(c) => node.on_run_prefill(*c, result, optional_failed),
            Self::Prepare(c, received_at) => node.on_prepare_decode(*c, received_at, result),
            Self::Decode(c) => node.on_start_decode(*c, result),
            Self::Bind(c) => node.on_bind_decode_target(*c, result),
            Self::Reclaim(c) => node.on_reclaim_move(*c, result),
            Self::Offload(c) => node.on_offload_handoff(*c, result),
            Self::Capture(c, t) => {
                if result.is_err() || node.drain.cache_closed() {
                    node.abort_optional_frontier(*c, t.reservation);
                } else {
                    node.start_frontier_capture_transfer(*c, *t);
                }
            }
        }
    }
}

type Publish = Box<dyn FnOnce() -> Result<(), CatalogError> + Send>;
type Prepared = Result<Publish, CatalogError>;

// An import can span a hot reattach even when the role is unchanged.
// Background moves do not carry a replica ID, so derive their local owners
// from the source and destination region IDs while the grant is current.
struct Grant {
    owners: Vec<(ReplicaId, u64, u64)>,
}

impl Grant {
    fn capture(node: &NodeMaster, cmd: &Command) -> Option<Self> {
        let mut owners = Vec::new();
        let mut capture = |rid| {
            let r = node.replicas.get(&rid)?;
            owners.push((rid, r.replica_epoch, r.role_generation));
            Some(())
        };
        if let Some((_, rid)) = cmd.request() {
            capture(rid)?;
        } else if matches!(cmd, Command::Reclaim(_) | Command::Offload(_)) {
            for (&rid, r) in &node.replicas {
                if cmd.references(|id| r.global_workspace_regions.contains(&id)) {
                    capture(rid)?;
                }
            }
        }
        Some(Self { owners })
    }

    fn current(&self, node: &NodeMaster) -> bool {
        self.owners.iter().all(|&(rid, epoch, role)| {
            node.replicas.get(&rid).is_some_and(|r| {
                r.accepting() && r.replica_epoch == epoch && r.role_generation == role
            })
        })
    }
}

struct Pending {
    command: Command,
    dependencies: HashSet<RouterRegionId>,
    grant: Option<Grant>,
    interest: Arc<AtomicBool>,
    running: Option<Receiver<Prepared>>,
    required: Option<Publish>,
    optional: HashSet<RouterRegionId>,
    deadline: Instant,
    invalid: bool,
    cancelled: bool,
    notices: Vec<(ReplicaId, Notice)>,
}

#[derive(Default)]
pub(super) struct Imports {
    queue: VecDeque<Pending>,
    workers: Vec<JoinHandle<()>>,
}

impl Imports {
    pub(super) fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    pub(super) fn deadline(&self) -> Option<Instant> {
        self.queue.front().map(|p| p.deadline)
    }

    pub(super) fn clear(&mut self) {
        self.queue.clear();
    }

    pub(super) fn shutdown(&mut self) {
        self.clear();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }

    pub(super) fn invalidate(&mut self, msg: &RegionFailedMsg) {
        for p in &mut self.queue {
            p.invalid |= p.command.exports().iter().any(|e| {
                msg.regions.contains(&e.region)
                    || (e.node == msg.dead_node
                        && msg
                            .retired_through
                            .is_some_and(|v| (e.incarnation, e.generation) <= v))
            }) || p.command.references(|id| msg.regions.contains(&id));
        }
    }

    fn cancel(&mut self, msg: &CancelOnNodeMsg) -> Vec<(RouterLeaseId, Option<RouterTicketId>)> {
        let mut preparations = Vec::new();
        for p in &mut self.queue {
            if let Some((id, rid)) = p.command.request()
                && id == msg.req_id
                && msg.replica_id.is_none_or(|r| r == rid)
            {
                if let Command::Prepare(c, _) = &mut p.command {
                    // No local DMA owns this lease. Keep the one-shot descriptors
                    // for other grants without waiting for I/O to acknowledge it.
                    preparations.push((c.lease, c.load_ticket));
                    p.command = Command::Announcement(
                        std::mem::take(&mut c.region_exports),
                        std::mem::take(&mut c.peer_addrs),
                    );
                    p.dependencies.clear();
                    p.grant = Some(Grant { owners: Vec::new() });
                } else {
                    p.cancelled = true;
                    p.interest.store(false, Ordering::Release);
                }
            }
        }
        preparations
    }

    /// Preserve one-shot descriptor publication for other grants but
    /// free terminal producer notices from a withdrawn destination.
    pub(super) fn release_binding(
        &mut self,
        req: ReqId,
        lease: RouterLeaseId,
    ) -> Vec<(ReplicaId, Notice)> {
        let mut notices = Vec::new();
        for p in &mut self.queue {
            if let Command::Bind(c) = &mut p.command
                && c.req_id == req
                && c.prefill_lease == lease
            {
                p.command = Command::Announcement(
                    std::mem::take(&mut c.region_exports),
                    std::mem::take(&mut c.peer_addrs),
                );
                p.dependencies.clear();
                notices.append(&mut p.notices);
            }
        }
        notices
    }

    pub(super) fn binding(
        &mut self,
        req: ReqId,
        lease: RouterLeaseId,
    ) -> Option<&mut Vec<(ReplicaId, Notice)>> {
        self.queue.iter_mut().find_map(|p| match &p.command {
            Command::Bind(c) if c.req_id == req && c.prefill_lease == lease => Some(&mut p.notices),
            _ => None,
        })
    }

    pub(super) fn shared_done(&mut self, msg: &SharedLoadDoneMsg) {
        for p in &mut self.queue {
            let (rid, tickets) = match &mut p.command {
                Command::Prefill(c) => (c.replica_id, &mut c.shared_tickets),
                Command::Decode(c) => (c.replica_id, &mut c.shared_tickets),
                Command::Prepare(c, _) => (c.replica_id, &mut c.shared_tickets),
                _ => continue,
            };
            if rid == msg.replica_id && tickets.contains(&msg.ticket) {
                tickets.retain(|ticket| *ticket != msg.ticket);
                p.cancelled |= !msg.ok;
                if !msg.ok {
                    p.interest.store(false, Ordering::Release);
                }
            }
        }
    }
}

fn spec(e: &RegionExport) -> RemoteRegionSpec {
    RemoteRegionSpec {
        mapping_generation: e.mapping_generation,
        incarnation: e.incarnation,
        generation: e.generation,
        region: EngineRegionId(e.region.0),
        node_id: e.node.0,
        rank: e.rank,
        parts: e
            .parts
            .iter()
            .map(|p| Part {
                base: p.base,
                stride: p.stride,
                len: p.len,
            })
            .collect(),
        sharding: e.sharding.clone(),
        transport_desc: e.transport_desc.clone(),
    }
}

impl NodeMaster {
    pub(super) fn cancel_imports(&mut self, msg: &CancelOnNodeMsg) {
        let req_id = msg.req_id;
        for (lease, ticket) in self.imports.cancel(msg) {
            // A duplicate prepare cannot acknowledge an active owner's fence.
            if self
                .prepared_decodes
                .get(&req_id)
                .is_some_and(|d| d.lease == lease)
                || self
                    .active_decodes
                    .get(&req_id)
                    .is_some_and(|d| d.lease == lease)
                || self
                    .cancelled_prepared
                    .get(&req_id)
                    .is_some_and(|&(last, _)| last >= lease)
            {
                continue;
            }
            self.retire_preparation(req_id, lease);
            if ticket.is_some() {
                self.enqueue_ctrl(OutboundCtrl::KvLoaded(KvLoadedMsg {
                    req_id,
                    ticket,
                    handoff: None,
                    ok: false,
                    error: Some("cancelled".into()),
                }));
            }
            self.enqueue_ctrl(OutboundCtrl::PreparationCancelled(req_id, lease));
        }
    }

    pub(super) fn submit_import(&mut self, command: Command) {
        // Capture dependencies at reception. Large slot tables should not
        // be scanned again on every heartbeat while a peer is unreachable.
        let mut dependencies = HashSet::new();
        let mut ordered = false;
        if !self.imports.is_empty() {
            let outstanding: HashSet<_> = self
                .imports
                .queue
                .iter()
                .flat_map(|p| p.command.exports().iter().map(|e| e.region))
                .collect();
            if !outstanding.is_empty() {
                command.references(|id| {
                    if outstanding.contains(&id) {
                        dependencies.insert(id);
                    }
                    false
                });
            }
            ordered = command.request().is_some_and(|id| {
                self.imports
                    .queue
                    .iter()
                    .any(|p| p.command.request() == Some(id))
            });
        }
        if command.exports().is_empty()
            && dependencies.is_empty()
            && !ordered
            && !command.waits_for_extent(self)
        {
            return command.resume(self, Ok(()), false);
        }
        if self.imports.queue.len() >= MAX_PENDING {
            return command.resume(
                self,
                Err(keel_transport::Error::NoSpace("pending region imports".into()).into()),
                false,
            );
        }
        let grant = Grant::capture(self, &command);
        self.imports.queue.push_back(Pending {
            invalid: !grant.as_ref().is_some_and(|g| g.current(self)),
            grant,
            interest: Arc::new(AtomicBool::new(true)),
            required: None,
            optional: command.optional(),
            command,
            dependencies,
            running: None,
            deadline: Instant::now() + self.config.rpc_timeout,
            cancelled: false,
            notices: Vec::new(),
        });
    }

    pub(super) fn spawn_import<T: Send + 'static>(
        &mut self,
        job: impl FnOnce() -> T + Send + 'static,
    ) -> Result<Receiver<T>, CatalogError> {
        self.imports.workers.retain(|h| !h.is_finished());
        if self.imports.workers.len() >= MAX_WORKERS {
            return Err(keel_transport::Error::NoSpace("region import workers".into()).into());
        }
        let wake = self.recovery_waker.clone();
        let (tx, rx) = mpsc::channel();
        let worker = Builder::new()
            .name("keel-import".into())
            .spawn(move || {
                let result = catch_unwind(AssertUnwindSafe(job));
                if let Ok(result) = result {
                    let _ = tx.send(result);
                }
                drop(tx);
                let waker = wake.lock().clone();
                if let Some(w) = waker {
                    w.wake();
                }
            })
            .map_err(|e| keel_transport::Error::Io(format!("spawn import: {e}")))?;
        self.imports.workers.push(worker);
        Ok(rx)
    }

    fn start_region_import(&mut self, index: usize) -> Result<Option<Publish>, CatalogError> {
        let pending = &self.imports.queue[index];
        let peers = pending.command.peers();
        let optional = pending.required.is_some();
        let specs: Vec<_> = pending
            .command
            .exports()
            .iter()
            .filter(|e| pending.optional.contains(&e.region) == optional)
            .map(spec)
            .collect();
        if specs.is_empty() {
            return Ok(Some(Box::new(|| Ok(()))));
        }
        let local = peers.iter().all(|(_, addr)| addr.starts_with("loopback:"))
            && specs
                .iter()
                .all(|s| peers.iter().any(|(id, _)| *id == s.node_id));
        let catalog = self.catalog.clone();
        let deadline = pending.deadline;
        let interest = Arc::downgrade(&pending.interest);
        let resolve = move || -> Prepared {
            let stopped = || {
                interest
                    .upgrade()
                    .is_none_or(|flag| optional && !flag.load(Ordering::Acquire))
            };
            Ok(Box::new(catalog.prepare_import_until(
                &peers, &specs, deadline, &stopped,
            )?))
        };
        if local {
            return resolve().map(Some);
        }
        let rx = self.spawn_import(resolve)?;
        self.imports.queue[index].running = Some(rx);
        Ok(None)
    }

    pub(super) fn drive_imports(&mut self, limit: usize) -> (usize, bool) {
        let mut peers = HashSet::new();
        let mut regions = HashSet::new();
        let mut requests = HashSet::new();
        let mut index = 0;
        let mut work = 0;
        while index < self.imports.queue.len() {
            if work >= limit {
                return (work, true);
            }
            let p = &self.imports.queue[index];
            let cmd = &p.command;
            let blocked = cmd.waits_for_extent(self)
                || cmd.request().is_some_and(|id| requests.contains(&id))
                || cmd
                    .exports()
                    .iter()
                    .any(|e| peers.contains(&e.node) || regions.contains(&e.region))
                || !regions.is_disjoint(&p.dependencies);
            let stale = !p.grant.as_ref().is_some_and(|g| g.current(self));
            let expired = Instant::now() >= p.deadline;
            let invalid = p.invalid || stale || (blocked && expired);
            let optional = p.required.is_some();
            let result = if invalid || (optional && p.cancelled) {
                Some(Err(CatalogError::Invalidated))
            } else if expired {
                Some(Err(keel_transport::Error::TimedOut.into()))
            } else if blocked {
                None
            } else if let Some(rx) = &p.running {
                match rx.try_recv() {
                    Ok(c) => Some(c),
                    Err(TryRecvError::Disconnected) => Some(Err(CatalogError::Invalidated)),
                    Err(TryRecvError::Empty) => None,
                }
            } else {
                match self.start_region_import(index) {
                    Ok(None) => {
                        work += 1;
                        None
                    }
                    Ok(Some(publish)) => Some(Ok(publish)),
                    Err(err) => Some(Err(err)),
                }
            };
            let Some(result) = result else {
                let cmd = &self.imports.queue[index].command;
                requests.extend(cmd.request());
                // A multi-owner transaction must not reserve an unrelated
                // owner's other regions while waiting for one slow member.
                if let Some(first) = cmd.exports().first()
                    && cmd.exports().iter().all(|e| e.node == first.node)
                {
                    peers.insert(first.node);
                }
                regions.extend(cmd.exports().iter().map(|e| e.region));
                index += 1;
                continue;
            };
            let p = &mut self.imports.queue[index];
            // Retain the required transaction independently of optional I/O.
            // An expired optional read can be discarded without losing it.
            if !optional
                && !p.cancelled
                && p.command
                    .exports()
                    .iter()
                    .any(|e| p.optional.contains(&e.region))
                && let Ok(publish) = result
            {
                p.required = Some(publish);
                p.running = None;
                work += 1;
                continue;
            }
            let p = self.imports.queue.remove(index).unwrap();
            let mut optional_failed = false;
            let result = if invalid {
                Err(CatalogError::Invalidated)
            } else if let Some(required) = p.required {
                required().map(|()| {
                    optional_failed = result.and_then(|publish| publish()).is_err();
                })
            } else {
                result.and_then(|publish| publish())
            };
            // A later grant can require a descriptor that was optional for
            // this request. Never fall through to a cached older mapping.
            if result.is_err() || optional_failed || (p.cancelled && !p.optional.is_empty()) {
                for next in self.imports.queue.iter_mut().skip(index) {
                    next.invalid |= p.command.exports().iter().any(|e| {
                        (result.is_err() || p.optional.contains(&e.region))
                            && next.dependencies.contains(&e.region)
                            && !next.command.exports().iter().any(|n| n.region == e.region)
                    });
                }
            }
            if let Err(err) = &result {
                self.event("node.region_import_failed")
                    .num("regions", p.command.exports().len() as u64)
                    .num("peers", p.command.peers().len() as u64)
                    .text("error", &err.to_string())
                    .warn()
                    .emit();
            }
            self.imported_peers
                .extend(p.command.exports().iter().map(|e| e.node.0));
            let result = if p.cancelled {
                Err(CatalogError::Invalidated)
            } else {
                result
            };
            let release_notices = matches!(&p.command, Command::Bind(c) if
                self.active_prefills.get(&c.req_id).is_some_and(|active|
                    active.replica_id==c.replica_id && active.lease==c.prefill_lease));
            match p.command {
                Command::Prefill(c) if stale => {
                    if p.grant.is_some_and(|grant| {
                        grant.owners.iter().any(|&(id, epoch, _)| {
                            self.replicas
                                .get(&id)
                                .is_some_and(|r| r.replica_epoch == epoch)
                        })
                    }) && self
                        .vision
                        .get(&c.job.req_id)
                        .is_some_and(|v| v.replica == c.replica_id)
                    {
                        self.release_vision(c.job.req_id);
                    }
                    self.send_prefill_error(
                        c.job.req_id,
                        c.replica_id,
                        c.lease,
                        ApiError::unavailable("replica_not_found", "stale prefill grant"),
                    );
                }
                Command::Bind(_) if stale && !release_notices => {}
                command => command.resume(self, result, optional_failed),
            }
            if release_notices {
                for (replica, notice) in p.notices {
                    self.handle_replica_notice(replica, notice);
                }
            }
            work += 1;
            if self.mover.access_lost() || self.needs_reregister || self.lifecycle_signal.is_some()
            {
                break;
            }
        }
        (work, false)
    }
}

#[cfg(test)]
mod tests {
    use super::super::recovery::tests::fixture;
    use super::*;
    use keel_transport::{FabricConfig, HostOpts};
    use std::net::TcpListener;

    fn announcement(node: u32, addr: String, desc: Vec<u8>) -> ReclaimMoveCmd {
        ReclaimMoveCmd {
            ticket: RouterTicketId(u64::from(node)),
            copies: Vec::new(),
            peer_addrs: vec![(NodeId(node), addr)],
            region_exports: vec![RegionExport {
                mapping_generation: 1,
                incarnation: 1,
                generation: 1,
                region: RouterRegionId(1000 + node),
                node: NodeId(node),
                kind: KindId(0),
                rank: 0,
                slots: 1,
                parts: vec![PartWire {
                    base: 0,
                    stride: 16,
                    len: 16,
                }],
                sharding: Vec::new(),
                transport_desc: desc,
            }],
        }
    }

    #[test]
    fn stalled_hello_allows_heartbeats_and_other_peer_publication() {
        let (mut node, mut router) = fixture();
        let slow = TcpListener::bind("127.0.0.1:0").unwrap();
        slow.set_nonblocking(true).unwrap();
        let healthy = Fabric::new(FabricConfig {
            control: Some(keel_transport::ControlConfig {
                listen: Some("127.0.0.1:0".parse().unwrap()),
                ..Default::default()
            }),
            cuda: None,
            ..Default::default()
        })
        .unwrap();
        let region = healthy.alloc_host(16, HostOpts::default()).unwrap();
        let desc = healthy.export(&region).unwrap().to_bytes();
        let addr = node.endpoint().addr();
        router
            .send(
                addr,
                &RECLAIM_MOVE,
                announcement(31, slow.local_addr().unwrap().to_string(), desc.clone()),
                SendOpts::default(),
            )
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        let socket = loop {
            node.poll();
            assert!(Instant::now() < deadline, "poll blocked waiting for hello");
            if let Ok((sock, _)) = slow.accept() {
                break sock;
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        let mut dependent = announcement(33, String::new(), vec![]);
        dependent.region_exports.clear();
        dependent.copies.push(SlotCopy {
            kind: KindId(0),
            anchor: LogicalAnchor::Page { index: 0 },
            src_node: NodeId(31),
            src: RouterSlotRef {
                region: RouterRegionId(1031),
                index: 0,
                span: None,
            },
            dst: RouterSlotRef {
                region: RouterRegionId(999),
                index: 0,
                span: None,
            },
        });
        for i in 0..112 {
            dependent.ticket = RouterTicketId(33 + i);
            router
                .send(addr, &RECLAIM_MOVE, dependent.clone(), SendOpts::default())
                .unwrap();
        }
        router
            .send(
                addr,
                &RECLAIM_MOVE,
                announcement(
                    32,
                    healthy.capabilities().control.unwrap().to_string(),
                    desc,
                ),
                SendOpts::default(),
            )
            .unwrap();
        node.config.heartbeat_interval = Duration::from_millis(5);
        let mut beats = 0;
        while beats < 3 || !node.catalog.is_imported(EngineRegionId(1032)) {
            node.poll();
            while let Some(ev) = router.poll() {
                if let Incoming::Message(env) = ev {
                    if env.method() == NODE_HEARTBEAT.id() {
                        beats += 1;
                    } else if env.method() == RECLAIM_DONE.id() {
                        assert_eq!(env.take(&RECLAIM_DONE).unwrap().ticket, RouterTicketId(32));
                    }
                }
            }
            assert!(
                Instant::now() < deadline,
                "healthy peer or heartbeat stalled"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(node.imports.queue.len(), 113);
        assert!(!node.is_drained());
        drop(socket);
        while !node.imports.is_empty() {
            node.poll();
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(!node.catalog.is_imported(EngineRegionId(1031)));
        let mut failed = HashSet::new();
        while let Some(ev) = router.poll() {
            if let Incoming::Message(env) = ev
                && env.method() == RECLAIM_DONE.id()
            {
                let receipt = env.take(&RECLAIM_DONE).unwrap();
                if receipt.ticket != RouterTicketId(32) {
                    assert!(!receipt.ok);
                    assert!(failed.insert(receipt.ticket));
                }
            }
        }
        assert_eq!(failed.len(), 113);
    }

    fn prepare_command(
        replica_id: ReplicaId,
        req_id: ReqId,
        lease: RouterLeaseId,
        ticket: RouterTicketId,
    ) -> PrepareDecodeCmd {
        let export = announcement(30, String::new(), vec![]);
        PrepareDecodeCmd {
            striped_kinds: vec![],
            role_generation: 0,
            replica_id,
            job: super::super::recovery::tests::decode_job(req_id),
            lease,
            prefill_node: NodeId(30),
            prefill_replica: ReplicaId(8),
            prefill_lease: RouterLeaseId(54),
            prompt_pages: 1,
            matched_pages: 0,
            prompt_usage: PromptUsage::default(),
            page_tables: vec![],
            boundary_slots: vec![],
            private_slots: vec![],
            loads: vec![],
            shared_tickets: vec![],
            load_ticket: Some(ticket),
            region_exports: export.region_exports,
            peer_addrs: export.peer_addrs,
            frontier_capture: false,
        }
    }

    #[test]
    fn expired_optional_import_keeps_the_required_transaction() {
        let (mut node, _router) = fixture();
        let cmd = announcement(30, String::new(), vec![]);
        node.submit_import(Command::Announcement(cmd.region_exports, cmd.peer_addrs));
        let p = &mut node.imports.queue[0];
        p.optional.insert(RouterRegionId(1030));
        let published = Arc::new(AtomicBool::new(false));
        let flag = published.clone();
        let (tx, rx) = mpsc::channel();
        p.running = Some(rx);
        tx.send(Ok(Box::new(move || {
            flag.store(true, Ordering::Release);
            Ok(())
        })))
        .unwrap();
        node.drive_imports(1);
        assert!(!published.load(Ordering::Acquire));
        let p = &mut node.imports.queue[0];
        assert!(p.required.is_some());
        let (late, rx) = mpsc::channel();
        p.running = Some(rx);
        p.deadline = Instant::now();
        let mut dependent = announcement(31, String::new(), vec![]);
        dependent.region_exports.clear();
        let slot = |region| RouterSlotRef {
            region: RouterRegionId(region),
            index: 0,
            span: None,
        };
        dependent.copies.push(SlotCopy {
            kind: KindId(0),
            anchor: LogicalAnchor::Page { index: 0 },
            src_node: NodeId(30),
            src: slot(1030),
            dst: slot(999),
        });
        node.submit_import(Command::Reclaim(Box::new(dependent)));
        node.drive_imports(1);
        assert!(published.load(Ordering::Acquire));
        assert!(node.imports.queue[0].invalid);
        node.drive_imports(1);
        assert!(
            late.send(Ok(Box::new(|| panic!("late optional publication"))))
                .is_err()
        );
        assert!(node.imports.is_empty());
    }

    #[test]
    fn slow_prepare_cannot_publish_or_start_across_reattach() {
        let (mut node, _router) = fixture();
        let replica_id = node.replica_ids()[0];
        node.replicas.get_mut(&replica_id).unwrap().role = ReplicaRole::Decode;
        let req = ReqId(88);
        let cmd = prepare_command(replica_id, req, RouterLeaseId(77), RouterTicketId(22));
        node.submit_import(Command::Prepare(Box::new(cmd), Instant::now()));
        let (tx, rx) = mpsc::channel();
        node.imports.queue[0].running = Some(rx);
        assert_eq!(node.drive_imports(1).0, 0);
        node.replicas.get_mut(&replica_id).unwrap().replica_epoch += 1;
        tx.send(Ok(Box::new(|| panic!("stale mapping published"))))
            .unwrap();
        assert_eq!(node.drive_imports(1).0, 1);
        assert!(node.imports.is_empty());
        assert!(!node.prepared_decodes.contains_key(&req));
        assert!(!node.pending_decode_builds.contains_key(&req));
        assert!(node.pending_moves.is_empty());
    }

    #[test]
    fn queued_prepare_cancel_acknowledges_before_import_even_with_early_commit() {
        let (mut node, mut router) = fixture();
        let replica_id = node.replica_ids()[0];
        node.replicas.get_mut(&replica_id).unwrap().role = ReplicaRole::Decode;
        let req_id = ReqId(77);
        let lease = RouterLeaseId(55);
        let ticket = RouterTicketId(10);
        let cmd = prepare_command(replica_id, req_id, lease, ticket);
        node.submit_import(Command::Prepare(Box::new(cmd), Instant::now()));
        let (tx, rx) = mpsc::channel();
        node.imports.queue[0].running = Some(rx);
        node.on_handoff_commit(HandoffCommitMsg {
            span_lengths: vec![],
            req_id,
            decode_lease: lease,
            replica_id,
            first_token: 1,
            first_token_logprob: None,
            sealed_pages: 1,
            prompt_usage: PromptUsage::default(),
            ok: true,
            error: None,
        });
        for _ in 0..2 {
            node.on_cancel(CancelOnNodeMsg {
                req_id,
                replica_id: Some(replica_id),
            });
        }
        node.poll();
        assert!(!node.pending_handoff_commits.contains_key(&req_id));
        assert_eq!(node.imports.queue[0].command.exports().len(), 1);
        let mut receipts = Vec::new();
        while let Some(Incoming::Message(msg)) = router.poll() {
            if msg.method() == KV_LOADED.id() {
                let load = msg.take(&KV_LOADED).unwrap();
                assert_eq!(load.ticket, Some(ticket));
                assert!(!load.ok);
                receipts.push("load");
            } else if msg.method() == keel_router::wire::PREPARATION_CANCELLED.id() {
                assert_eq!(
                    msg.take(&keel_router::wire::PREPARATION_CANCELLED).unwrap(),
                    (req_id, lease)
                );
                receipts.push("cancel");
            } else {
                assert_ne!(msg.method(), FINISH_LEASE.id());
            }
        }
        assert_eq!(receipts, ["load", "cancel"]);
        drop(tx);
        node.poll();
        assert!(node.imports.is_empty());
        assert!(!node.prepared_decodes.contains_key(&req_id));
        assert!(router.poll().is_none());
    }

    #[test]
    fn invalidation_or_session_loss_discards_a_ready_import() {
        let (mut node, _router) = fixture();
        for lost in [false, true] {
            let cmd = announcement(30, String::new(), vec![]);
            node.submit_import(Command::Reclaim(Box::new(cmd)));
            let (tx, rx) = mpsc::channel();
            node.imports.queue.front_mut().unwrap().running = Some(rx);
            let published = Arc::new(AtomicBool::new(false));
            let flag = published.clone();
            tx.send(Ok(Box::new(move || {
                flag.store(true, Ordering::Release);
                Ok(())
            })))
            .unwrap();
            if lost {
                node.mark_router_peer_lost();
            } else {
                node.on_region_failed(RegionFailedMsg {
                    dead_node: NodeId(30),
                    regions: vec![RouterRegionId(1030)],
                    retired_through: None,
                });
            }
            node.drive_imports(1);
            assert!(node.imports.is_empty());
            assert!(!published.load(Ordering::Acquire));
        }
    }

    #[test]
    fn preconnect_hints_are_independent_and_deduplicated() {
        let fabric = Arc::new(
            Fabric::new(FabricConfig {
                cuda: None,
                ..Default::default()
            })
            .unwrap(),
        );
        let listeners = [0, 1].map(|_| TcpListener::bind("127.0.0.1:0").unwrap());
        let mut warm = PreconnectWorker::default();
        for listener in &listeners {
            listener.set_nonblocking(true).unwrap();
            for _ in 0..3 {
                warm.enqueue(&fabric, listener.local_addr().unwrap());
            }
        }
        let deadline = Instant::now() + Duration::from_secs(1);
        let sockets = listeners.each_ref().map(|listener| {
            loop {
                if let Ok((sock, _)) = listener.accept() {
                    break sock;
                }
                assert!(Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(1));
            }
        });
        assert_eq!(warm.active.len(), 2);
        drop(sockets);
        warm.shutdown();
    }
}
