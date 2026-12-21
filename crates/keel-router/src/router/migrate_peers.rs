//! A handoff is scoped to the original Link sessions. The host owns the
//! durable decision and drives each barrier on the router owner thread.
use super::*;
use crate::wire::handoff::{Action, BIND, BOUND, Command, HANDOFF, Key, Phase, RECEIPT, Receipt};
use keel_link::{Incarnation, SessionId, Target};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerTransfer {
    pub cluster: u128,
    pub attempt: u128,
    pub source_epoch: u64,
    pub target_epoch: u64,
    pub term: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerManifest {
    pub transfer: WorkerTransfer,
    lanes: Vec<Lane>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Lane {
    key: Key,
    process: String,
    process_id: Incarnation,
    source: Addr,
    session: SessionId,
}

impl WorkerManifest {
    pub fn lanes(&self) -> impl Iterator<Item = Key> + '_ {
        self.lanes.iter().map(|lane| lane.key)
    }

    fn validate(&self) -> Result<(), String> {
        let t = self.transfer;
        if t.cluster == 0
            || t.attempt == 0
            || t.source_epoch == 0
            || t.target_epoch == 0
            || t.source_epoch == t.target_epoch
            || matches!(t.term, 0 | u64::MAX)
        {
            return Err("invalid worker transfer identity".into());
        }
        let mut addresses = HashSet::new();
        let mut owners = HashSet::new();
        let mut nodes = HashSet::new();
        for lane in &self.lanes {
            let k = lane.key;
            if k.cluster != t.cluster
                || k.attempt != t.attempt
                || k.source_epoch != t.source_epoch
                || k.target_epoch != t.target_epoch
                || k.term != t.term
                || lane.process.is_empty()
                || lane.source.peer == Peer::LOCAL
                || !nodes.insert(k.node_id)
                || !addresses.insert(lane.source)
                || !owners.insert((&lane.process, lane.source.ep))
            {
                return Err("invalid or duplicate worker lane".into());
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Preparing,
    Prepared,
    Sealing,
    Sealed,
    Aborting,
    Activating,
    Released,
    Passive,
    Receiving,
}

pub(super) struct WorkerHandoff {
    roster: WorkerManifest,
    stage: Stage,
    bindings: HashMap<NodeId, (Addr, SessionId)>,
    sent: HashSet<NodeId>,
    active: HashSet<NodeId>,
    gateway_cuts: HashSet<Addr>,
    replay_gateways: HashSet<(Addr, Option<(SessionId, Incarnation)>)>,
    receipts: HashSet<NodeId>,
    failure: Option<String>,
}

impl WorkerHandoff {
    fn new(roster: WorkerManifest, stage: Stage) -> Self {
        Self {
            roster,
            stage,
            bindings: HashMap::new(),
            sent: HashSet::new(),
            active: HashSet::new(),
            gateway_cuts: HashSet::new(),
            replay_gateways: HashSet::new(),
            receipts: HashSet::new(),
            failure: None,
        }
    }

    fn check(&self) -> Result<(), String> {
        match &self.failure {
            None => Ok(()),
            Some(error) => Err(error.clone()),
        }
    }

    pub(super) fn blocks_dispatch(&self) -> bool {
        !matches!(self.stage, Stage::Preparing | Stage::Prepared)
    }

    fn receipt(&mut self, from: Addr, session: SessionId, receipt: Receipt) {
        let Receipt { key, phase } = receipt;
        let id = key.node_id;
        let Some(lane) = self.roster.lanes.iter().find(|l| l.key == key) else {
            return;
        };
        let target = matches!(self.stage, Stage::Passive | Stage::Receiving);
        if target {
            if self.bindings.get(&id) != Some(&(from, session)) {
                return;
            }
        } else if !self.sent.contains(&id) || (from, session) != (lane.source, lane.session) {
            return;
        }
        if target && phase == Phase::Active && self.stage == Stage::Receiving {
            self.active.insert(id);
        } else if target && phase == Phase::CaughtUp && self.stage == Stage::Receiving {
            if self.active.contains(&id) {
                self.receipts.insert(id);
            } else {
                self.failure = Some("worker report barrier preceded activation".into());
            }
        } else if phase == Phase::Rejected && self.stage != Stage::Aborting {
            self.failure = Some(format!("worker {} rejected handoff", id.0));
        } else if matches!(
            (self.stage, phase),
            (Stage::Preparing, Phase::Prepared)
                | (Stage::Sealing, Phase::Sealed)
                | (Stage::Aborting, Phase::Resumed)
                | (Stage::Activating, Phase::Active)
        ) {
            self.receipts.insert(id);
        } else if target && phase == Phase::Active {
            self.failure = Some("activation before target grant".into());
        }
    }

    fn bind(
        &mut self,
        link: &keel_link::Link,
        ep: &Endpoint,
        from: Addr,
        session: SessionId,
        process: Incarnation,
        key: Key,
    ) {
        if self.stage != Stage::Passive {
            return;
        }
        let Some(lane) = self.roster.lanes.iter().find(|l| l.key == key) else {
            return;
        };
        if from.ep != lane.source.ep
            || lane.process_id != process
            || link.peer_name(from.peer).as_deref() != Some(&lane.process)
        {
            return;
        }
        if self
            .bindings
            .get(&key.node_id)
            .is_some_and(|b| *b != (from, session))
        {
            self.failure = Some("worker replaced its passive session".into());
            return;
        }
        match ep.send(
            Target::Session(from, session),
            &BOUND,
            key,
            SendOpts::default(),
        ) {
            Ok(()) => {
                self.bindings.insert(key.node_id, (from, session));
            }
            Err(keel_link::Error::Full) => {}
            Err(e) => self.failure = Some(format!("worker bind failed: {e}")),
        }
    }
}

impl<P: RouterPolicy> RouterEndpoint<P> {
    /// Supply the resulting roster to the successor over the authenticated host channel.
    pub fn migration_workers(&self, transfer: WorkerTransfer) -> Result<WorkerManifest, String> {
        let mut lanes = Vec::new();
        for node in self.router.cluster.all_nodes() {
            if matches!(
                node.lifecycle,
                NodeLifecycle::Failed | NodeLifecycle::Deregistered
            ) {
                if self.router.unfenced_operations(node.id) != 0 {
                    return Err("retired worker still owns unfenced operations".into());
                }
                continue;
            }
            let source = node.control_addr.ok_or("worker has no control endpoint")?;
            let (session, process_id) = self
                .link
                .session(source.peer)
                .ok_or("worker needs a live remote control session")?;
            if source.peer == Peer::LOCAL
                || source.ep != EpId::of(&node.control_ep)
                || self.link.peer_name(source.peer).as_deref() != Some(&node.proc_name)
                || !self.sessions.live_source(
                    &self.router.cluster,
                    source,
                    Some((session, process_id)),
                )
                || self
                    .sessions
                    .source_node(source, Some((session, process_id)))
                    != Some(node.id)
            {
                return Err(format!("worker {} registration changed", node.id.0));
            }
            let key = Key {
                cluster: transfer.cluster,
                attempt: transfer.attempt,
                source_epoch: transfer.source_epoch,
                target_epoch: transfer.target_epoch,
                term: transfer.term,
                node_id: node.id,
                incarnation: node.incarnation,
                generation: node.assignment_generation,
            };
            lanes.push(Lane {
                key,
                process: node.proc_name.clone(),
                process_id,
                source,
                session,
            });
        }
        let manifest = WorkerManifest { transfer, lanes };
        manifest.validate()?;
        Ok(manifest)
    }

    /// Arm the successor before the first Prepare can reach a worker.
    pub fn migration_accept_workers(&mut self, manifest: WorkerManifest) -> Result<(), String> {
        if self.worker_handoff.is_some() {
            return Err("worker barrier in progress".into());
        }
        manifest.validate()?;
        if self.router.master_epoch() != manifest.transfer.target_epoch {
            return Err("worker transfer target epoch mismatch".into());
        }
        self.worker_handoff = Some(WorkerHandoff::new(manifest, Stage::Passive));
        Ok(())
    }

    /// The host must drive Link independently if its runtime source is attached.
    pub fn migration_prepare_workers(
        &mut self,
        manifest: WorkerManifest,
        target_peer: String,
        target_ep: String,
        deadline: Instant,
    ) -> Result<(), String> {
        if self.router.master_epoch() != manifest.transfer.source_epoch {
            return Err("worker transfer source epoch mismatch".into());
        }
        if self.worker_handoff.is_some() || self.migration_workers(manifest.transfer)? != manifest {
            return Err("worker roster changed or barrier in progress".into());
        }
        self.worker_handoff = Some(WorkerHandoff::new(manifest, Stage::Preparing));
        self.drive_workers(
            Action::Prepare {
                target_peer,
                target_ep,
            },
            deadline,
        )?;
        self.worker_handoff.as_mut().unwrap().stage = Stage::Prepared;
        Ok(())
    }

    /// Stop ordinary dispatch before sending Seal. Process old reports without
    /// flushing their follow-up actions. They belong to the final effects image.
    pub fn migration_seal_workers(&mut self, deadline: Instant) -> Result<(), String> {
        let state = self
            .worker_handoff
            .as_mut()
            .ok_or("worker barrier missing")?;
        if state.stage != Stage::Prepared {
            return Err("workers not prepared".into());
        }
        state.check()?;
        state.stage = Stage::Sealing;
        state.receipts.clear();
        self.drive_workers(Action::Seal, deadline)?;
        self.worker_handoff.as_mut().unwrap().stage = Stage::Sealed;
        Ok(())
    }

    /// Call on A only after the irrevocable release to B. Failure cannot roll back.
    pub fn migration_activate_workers(&mut self, deadline: Instant) -> Result<(), String> {
        self.migration_activate_slice(deadline)?
            .then_some(())
            .ok_or_else(|| "worker activation timed out".into())
    }

    /// Continue the same committed activation. Missing receipts remain pending.
    pub fn migration_activate_slice(&mut self, deadline: Instant) -> Result<bool, String> {
        let state = self
            .worker_handoff
            .as_mut()
            .ok_or("worker barrier missing")?;
        match state.stage {
            Stage::Sealed => {
                state.stage = Stage::Activating;
                state.receipts.clear();
            }
            Stage::Activating => {}
            Stage::Released => return Ok(true),
            _ => return Err("workers not sealed".into()),
        }
        if !self.drive_worker_slice(Action::Activate, deadline)? {
            return Ok(false);
        }
        self.worker_handoff.as_mut().unwrap().stage = Stage::Released;
        Ok(true)
    }

    /// Both endpoints discard a failed attempt only on the host's abort decision.
    pub fn migration_abort_workers(&mut self, deadline: Instant) -> Result<(), String> {
        self.migration_abort_slice(deadline)?
            .then_some(())
            .ok_or_else(|| "worker abort timed out".into())
    }

    /// After a durable abort, resume surviving lanes without losing prior receipts
    /// when the owner yields. A disconnected registration must retire normally.
    pub fn migration_abort_slice(&mut self, deadline: Instant) -> Result<bool, String> {
        let Some(state) = self.worker_handoff.as_mut() else {
            return Ok(true);
        };
        match state.stage {
            Stage::Activating | Stage::Released | Stage::Receiving => {
                return Err("worker activation is irrevocable".into());
            }
            Stage::Passive => {}
            _ => {
                if state.stage != Stage::Aborting {
                    state.stage = Stage::Aborting;
                    state.receipts.clear();
                }
                state.failure = None;
                if !self.drive_worker_slice(Action::Abort, deadline)? {
                    return Ok(false);
                }
            }
        }
        self.worker_handoff = None;
        Ok(true)
    }

    fn drive_workers(&mut self, action: Action, deadline: Instant) -> Result<(), String> {
        self.drive_worker_slice(action, deadline)?
            .then_some(())
            .ok_or_else(|| "worker barrier timed out".into())
    }

    fn drive_worker_slice(&mut self, action: Action, deadline: Instant) -> Result<bool, String> {
        let mut retry = Instant::now();
        let mut backoff = Duration::from_millis(2);
        loop {
            let state = self.worker_handoff.as_mut().unwrap();
            state.check()?;
            let now = Instant::now();
            let abort = state.stage == Stage::Aborting;
            let needed = if abort {
                state.sent.len()
            } else {
                state.roster.lanes.len()
            };
            if state.receipts.len() == needed {
                if !abort && state.stage != Stage::Activating {
                    let roster = &self.worker_handoff.as_ref().unwrap().roster;
                    if self.migration_workers(roster.transfer)? != *roster {
                        return Err("worker roster changed during barrier".into());
                    }
                }
                return Ok(true);
            }
            if now >= deadline {
                return Ok(false);
            }
            if now >= retry {
                retry = now + backoff;
                backoff = (backoff * 2).min(Duration::from_millis(50));
                let mut send_error = None;
                let mut lost = Vec::new();
                for lane in &state.roster.lanes {
                    let id = lane.key.node_id;
                    if state.receipts.contains(&id) || (abort && !state.sent.contains(&id)) {
                        continue;
                    }
                    let command = Command {
                        key: lane.key,
                        action: action.clone(),
                    };
                    match self.endpoint.send(
                        Target::Session(lane.source, lane.session),
                        &HANDOFF,
                        command,
                        SendOpts::default(),
                    ) {
                        Ok(()) => {
                            state.sent.insert(id);
                        }
                        Err(_)
                            if abort
                                && self.link.session(lane.source.peer)
                                    != Some((lane.session, lane.process_id)) =>
                        {
                            // The original connection cannot resume. Exclude only
                            // that lane after normal retirement, never a live peer
                            // or a peer whose send queue happens to be full.
                            lost.push((id, lane.source.peer, lane.session));
                        }
                        Err(keel_link::Error::Full) => {}
                        Err(e) => send_error = Some(format!("worker {} handoff: {e}", id.0)),
                    }
                }
                if !lost.is_empty() {
                    for (id, peer, session) in lost {
                        self.disconnect_session(peer, session);
                        self.worker_handoff.as_mut().unwrap().sent.remove(&id);
                    }
                    self.router.mark_partial_sweeps_changed();
                    if send_error.is_none() {
                        continue;
                    }
                }
                if let Some(error) = send_error {
                    return Err(error);
                }
            }
            self.worker_input(deadline);
        }
    }

    fn worker_input(&mut self, deadline: Instant) {
        self.link.poll();
        let timeout = deadline
            .saturating_duration_since(Instant::now())
            .min(Duration::from_millis(1));
        if let Some(ev) = self.endpoint.poll_timeout(Some(timeout)) {
            self.worker_event(ev);
        }
    }

    fn worker_event(&mut self, event: Incoming) {
        let state = self.worker_handoff.as_mut().unwrap();
        // Lead triggers record the entire receive queue, including the
        // barrier messages following the producer's last report.
        if !matches!(
            state.stage,
            Stage::Passive | Stage::Activating | Stage::Released
        ) {
            self.router.received_events += 1;
        }
        if let Incoming::Message(env) = &event
            && env.method() == crate::wire::handoff::GATEWAY_CAUGHT_UP.id()
        {
            let from = env.from();
            let session = env.source_session();
            let Incoming::Message(env) = event else {
                unreachable!()
            };
            if state.stage == Stage::Receiving
                && session.is_some()
                && session == self.link.session(from.peer)
                && self
                    .gateways
                    .bindings()
                    .any(|binding| binding == (from, session))
                && env.take(&crate::wire::handoff::GATEWAY_CAUGHT_UP).ok()
                    == Some(state.roster.transfer.attempt)
            {
                state.gateway_cuts.insert(from);
            }
            return;
        }
        match &event {
            Incoming::Message(env) if env.method() == BIND.id() || env.method() == RECEIPT.id() => {
                self.handle_incoming(event)
            }
            _ if matches!(state.stage, Stage::Activating | Stage::Released) => {
                if let Incoming::Request(req) = event {
                    req.reject(RejectReason::Busy);
                }
            }
            _ if state.stage == Stage::Passive => {
                // Gateways may preconnect, but have no authority to claim
                // blocks or send requests before the target is activated.
                match event {
                    Incoming::Request(req) => req.reject(RejectReason::Busy),
                    Incoming::Message(_) => {
                        state.failure = Some("unexpected report on passive router".into())
                    }
                    _ => {}
                }
            }
            _ => {
                self.handle_incoming(event);
                self.router.mark_partial_sweeps_changed();
            }
        }
    }

    pub(super) fn worker_message(&mut self, env: keel_link::Envelope) {
        let Some(state) = self.worker_handoff.as_mut() else {
            return;
        };
        let Some((session, process)) = env.source_session() else {
            return;
        };
        let from = env.from();
        if env.method() == BIND.id() {
            if let Ok(key) = env.take(&BIND) {
                state.bind(&self.link, &self.endpoint, from, session, process, key);
            }
        } else if let Ok(receipt) = env.take(&RECEIPT) {
            state.receipt(from, session, receipt);
        }
    }

    /// Poll handshake messages only. B must remain passive until the durable grant.
    pub fn migration_poll_passive(&mut self) -> Result<bool, String> {
        if self
            .worker_handoff
            .as_ref()
            .is_none_or(|s| s.stage != Stage::Passive)
        {
            return Err("target is not passive".into());
        }
        self.link.poll();
        for _ in 0..256 {
            let Some(ev) = self.endpoint.poll() else {
                break;
            };
            self.worker_event(ev);
        }
        let state = self.worker_handoff.as_ref().unwrap();
        state.check()?;
        if state.bindings.len() != state.roster.lanes.len() {
            return Ok(false);
        }
        self.migration_verify_workers()?;
        Ok(true)
    }

    /// Resolve a surviving gateway by process identity, including an endpoint
    /// whose address was local to the outgoing router.
    pub fn migration_gateway_peer(
        &self,
        process: &str,
        incarnation: Incarnation,
        source: Addr,
    ) -> Result<Addr, String> {
        let peer = self.link.peer(process);
        if peer == Peer::LOCAL
            || self
                .link
                .session(peer)
                .is_none_or(|(_, id)| id != incarnation)
        {
            return Err("gateway is not connected with its original process identity".into());
        }
        Ok(Addr {
            peer,
            ep: source.ep,
        })
    }

    /// Merge this remap with the gateway bindings before installing the topology.
    pub fn migration_verify_workers(&self) -> Result<HashMap<Addr, Addr>, String> {
        let state = self
            .worker_handoff
            .as_ref()
            .ok_or("worker barrier missing")?;
        if !matches!(state.stage, Stage::Passive | Stage::Receiving) {
            return Err("not a worker handoff target".into());
        }
        state.check()?;
        let mut remap = HashMap::new();
        for lane in &state.roster.lanes {
            let (addr, session) = *state
                .bindings
                .get(&lane.key.node_id)
                .ok_or("missing worker binding")?;
            if self.link.session(addr.peer) != Some((session, lane.process_id)) {
                return Err("worker passive session lost".into());
            }
            remap.insert(lane.source, addr);
        }
        Ok(remap)
    }

    /// Call on B after commit and topology rebind, before enabling ordinary polling.
    pub fn migration_wait_workers(&mut self, deadline: Instant) -> Result<(), String> {
        self.migration_replay_slice(deadline)?
            .then_some(())
            .ok_or_else(|| "worker activation receipts timed out".into())
    }

    /// Yield without losing the partial set of active workers and FIFO markers.
    pub fn migration_replay_slice(&mut self, deadline: Instant) -> Result<bool, String> {
        let state = self
            .worker_handoff
            .as_mut()
            .ok_or("worker barrier missing")?;
        if !matches!(state.stage, Stage::Passive | Stage::Receiving) {
            return Err("not a worker handoff target".into());
        }
        if state.stage == Stage::Passive {
            state.replay_gateways = self.gateways.bindings().collect();
            state.stage = Stage::Receiving;
        }
        self.migration_check_rebound_workers()?;
        loop {
            let state = self.worker_handoff.as_ref().unwrap();
            state.check()?;
            let gateways = &state.replay_gateways;
            if gateways
                .iter()
                .any(|(a, s)| self.link.session(a.peer) != *s)
            {
                return Err("old gateway disconnected before replay".into());
            }
            if state.receipts.len() == state.roster.lanes.len()
                && gateways.iter().all(|(a, _)| state.gateway_cuts.contains(a))
            {
                break;
            }
            if Instant::now() >= deadline {
                return Ok(false);
            }
            self.worker_input(deadline);
        }
        self.migration_check_rebound_workers()?;
        let state = self.worker_handoff.take().unwrap();
        let now = Instant::now();
        for lane in state.roster.lanes {
            self.router
                .cluster
                .node_mut(lane.key.node_id)
                .unwrap()
                .last_heartbeat = now;
        }
        self.router.mark_partial_sweeps_changed();
        self.pending_poll = true;
        Ok(true)
    }

    /// Check the installed membership against the frozen roster before commitment.
    pub fn migration_check_rebound_workers(&self) -> Result<(), String> {
        self.migration_verify_workers()?;
        let state = self.worker_handoff.as_ref().unwrap();
        let roster = self.migration_workers(state.roster.transfer)?;
        if roster.lanes.len() != state.roster.lanes.len()
            || roster
                .lanes
                .iter()
                .zip(&state.roster.lanes)
                .any(|(lane, old)| {
                    state.bindings.get(&lane.key.node_id) != Some(&(lane.source, lane.session))
                        || old.key != lane.key
                        || old.process_id != lane.process_id
                })
        {
            return Err("installed topology differs from worker bindings".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
