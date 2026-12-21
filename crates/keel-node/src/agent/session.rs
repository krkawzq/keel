//! Managed identity negotiation, reconnect policy and standby mailbox.
use super::*;

struct Registration(RegistrationProbe);

impl Drop for Registration {
    fn drop(&mut self) {
        *self.0.lock() = None;
    }
}

impl NodeAgent {
    pub(super) fn run_sessions(&mut self, shutdown: Arc<AtomicBool>) -> Result<(), NodeError> {
        let mut termination = Termination::new(shutdown, self.config.shutdown_timeout);
        termination.deadline = self.stop_deadline.clone();
        let result = self.drive_sessions(&termination);
        if termination.expired() {
            self.observe(AgentEvent::Expired);
        }
        result
    }
    fn drive_sessions(&mut self, termination: &Termination) -> Result<(), NodeError> {
        let mut last_incarnation = IncarnationId(0);
        let mut build_failures = 0u32;

        while !termination.requested() {
            let reconnect = last_incarnation != IncarnationId(0);
            if reconnect && self.config.on_disconnect == DisconnectPolicy::Exit {
                return Ok(());
            }
            if reconnect {
                self.observe(AgentEvent::Rejoining);
            }
            let await_controller =
                reconnect && self.config.on_disconnect == DisconnectPolicy::AwaitController;
            if reconnect && build_failures != 0 {
                let backoff = self
                    .config
                    .hello_retry_backoff
                    .max(Duration::from_millis(100))
                    .saturating_mul(1 << (build_failures - 1).min(8))
                    .min(Duration::from_secs(30));
                if self.sleep_with_shutdown(backoff, termination) {
                    break;
                }
            }
            let incarnation = mint_incarnation(last_incarnation);
            last_incarnation = incarnation;

            let reply = match self.handshake_hello(incarnation, await_controller, termination) {
                HelloOutcome::Connected(reply) => *reply,
                HelloOutcome::Shutdown => return Ok(()),
                HelloOutcome::Retired => {
                    build_failures = build_failures.saturating_add(1);
                    continue;
                }
                HelloOutcome::Rejected => {
                    return Err(NodeError::Registration("node admission rejected".into()));
                }
            };

            self.handoff.new_incarnation(&self.link);
            self.handoff.registration = Some(self.registered.clone());
            self.observe(AgentEvent::Connected(reply.node_id, incarnation));
            let _registration = Registration(self.registered.clone());
            *self.registered.lock() = Some(Box::new(
                self.link
                    .session_probe(self.config.router_addr.peer, self.session),
            ));
            self.observe(AgentEvent::Registered);
            let node_id = reply.node_id;
            keel_observability::Event::new("node", "node.connected")
                .num("node", node_id.0.into())
                .num("incarnation", incarnation.0)
                .flag("reconnect", reconnect)
                .emit();
            let mut pending_assignment = reply.assignment;
            let mut last_generation = 0;

            let mut requested_exit = false;
            let mut standby = false;
            while !termination.expired() {
                if self.link.session(self.config.router_addr.peer) != self.session {
                    break;
                }
                self.handoff.standby_receipt(
                    self.endpoint.as_ref().expect("agent endpoint"),
                    self.config.router_addr,
                    self.session,
                );
                if let Some(remaining) = termination.remaining()
                    && !self.handoff.sealed()
                {
                    if let Some(assignment) = pending_assignment.take() {
                        last_generation = assignment.generation;
                        if !self.send_workload_stopped(
                            node_id,
                            incarnation,
                            last_generation,
                            termination,
                        ) {
                            break;
                        }
                    }
                    if !requested_exit {
                        let result = self.endpoint().send(
                            self.config.router_addr,
                            &keel_router::wire::DRAIN_REQUEST,
                            keel_router::wire::DrainRequestMsg {
                                node_id,
                                incarnation,
                                generation: last_generation,
                                timeout_ms: remaining.as_millis().clamp(1, u64::MAX as u128) as u64,
                            },
                            SendOpts {
                                prio: Prio::Normal,
                                flush: Flush::Now,
                            },
                        );
                        match result {
                            Ok(()) => requested_exit = true,
                            Err(keel_link::Error::Full) => {}
                            Err(_) => break,
                        }
                    }
                } else if let Some(assignment) = pending_assignment.take() {
                    standby = false;
                    let generation = assignment.generation;
                    let start = Instant::now();
                    let event = |name| {
                        keel_observability::Event::new("node", name)
                            .num("node", node_id.0.into())
                            .num("incarnation", incarnation.0)
                            .num("assignment_generation", generation)
                    };
                    event("workload.starting").emit();
                    last_generation = generation;
                    let mut interrupted = None;
                    let built = self.build_assignment(
                        node_id,
                        incarnation,
                        &assignment,
                        termination,
                        &mut interrupted,
                    );

                    let elapsed = start.elapsed();
                    let failed = interrupted.is_none() && built.is_err();
                    if interrupted.is_none() && built.is_ok() {
                        self.observe(AgentEvent::Built);
                        event("workload.built")
                            .duration("duration_us", elapsed)
                            .emit();
                    }
                    let outcome = if let Some(outcome) = interrupted {
                        drop(built);
                        if matches!(outcome, ActiveRunOutcome::Reassign(_)) {
                            self.observe(AgentEvent::Reassigning);
                        }
                        outcome
                    } else {
                        match built {
                            Ok(workload) => {
                                match self.run_active_workload(
                                    node_id,
                                    incarnation,
                                    generation,
                                    workload,
                                    termination,
                                ) {
                                    Ok(outcome) => outcome,
                                    Err(error) => {
                                        self.observe(AgentEvent::Failed);
                                        self.retire_transport();
                                        self.observe(AgentEvent::Stopped);
                                        return Err(error);
                                    }
                                }
                            }
                            Err(err) => {
                                eprintln!(
                                    "keel-node: workload.build_failed (node={} incarnation={} gen={} elapsed={:.2}s): {err}",
                                    node_id.0,
                                    incarnation.0,
                                    generation,
                                    elapsed.as_secs_f64(),
                                );
                                event("workload.build_failed")
                                    .duration("duration_us", elapsed)
                                    .text("error", &err)
                                    .error()
                                    .emit();
                                ActiveRunOutcome::StopWorkload
                            }
                        }
                    };
                    // Spawning a headless process proves neither readiness nor
                    // liveness. Charge premature exits to the same retry series.
                    if failed || matches!(outcome, ActiveRunOutcome::MemberExited) {
                        self.observe(AgentEvent::Failed);
                        build_failures = build_failures.saturating_add(1);
                    } else {
                        build_failures = 0;
                    }
                    if let ActiveRunOutcome::StartupShutdown { timed_out } = outcome {
                        self.observe(AgentEvent::Shutdown { timed_out });
                    }
                    if matches!(outcome, ActiveRunOutcome::Fenced) {
                        self.observe(AgentEvent::Fenced);
                    }
                    if matches!(outcome, ActiveRunOutcome::TransportLost) {
                        // Never drop or join a fenced Fabric whose rail thread may be
                        // blocked on an unconfirmed DMA request: abandoning the
                        // handle lets the process exit immediately so the OS reaps
                        // RDMA QPs and GPU state atomically.
                        if let Some(transport) = self.transport.take() {
                            std::mem::forget(transport);
                        }
                        self.observe(AgentEvent::Stopped);
                        event("workload.stopped")
                            .duration("transport_retire_us", Duration::ZERO)
                            .duration("duration_us", start.elapsed())
                            .emit();
                        return Err(NodeError::Registration(
                            "KV transport fenced, replacement process required".into(),
                        ));
                    }
                    let retire_start = Instant::now();
                    self.retire_transport();
                    self.observe(AgentEvent::Stopped);
                    event("workload.stopped")
                        .duration("transport_retire_us", retire_start.elapsed())
                        .duration("duration_us", start.elapsed())
                        .emit();
                    match outcome {
                        ActiveRunOutcome::TransportLost => unreachable!(),
                        ActiveRunOutcome::Shutdown | ActiveRunOutcome::StartupShutdown { .. } => {
                            return Ok(());
                        }
                        ActiveRunOutcome::Fenced | ActiveRunOutcome::Rehandshake => break,
                        ActiveRunOutcome::StopWorkload | ActiveRunOutcome::MemberExited => {}
                        ActiveRunOutcome::Reassign(next) => pending_assignment = Some(*next),
                    }
                    if !self.send_workload_stopped(node_id, incarnation, generation, termination) {
                        break;
                    }
                    continue;
                }

                if !standby {
                    self.observe(AgentEvent::Standby);
                    standby = true;
                }
                if let Some(observer) = &self.observer
                    && !self.handoff.sealed()
                {
                    report_hooks(
                        observer.as_ref(),
                        self.endpoint(),
                        self.config.router_addr,
                        node_id,
                        incarnation,
                        last_generation,
                    );
                }
                // Standby: wait for ASSIGN_NODE_SPEC / STOP_WORKLOAD / FENCE_NODE / SHUTDOWN_NODE
                // or Router disconnect without releasing `control_ep`.
                let Some(ev) = self.poll_or_wait(STANDBY_WAIT_SLICE) else {
                    continue;
                };

                match ev {
                    Incoming::Message(env) if crate::handoff::Handoff::handles(&env) => {
                        self.handoff.handle(
                            env,
                            crate::handoff::Lane {
                                link: &self.link,
                                endpoint: self.endpoint.as_ref().expect("agent endpoint"),
                                router: &mut self.config.router_addr,
                                session: &mut self.session,
                                workload: (node_id, incarnation, last_generation),
                                ready: !termination.requested() && !requested_exit,
                                settled: true,
                                chunk_migration: None,
                            },
                        );
                    }
                    Incoming::Peer(PeerEvent::Up { .. }) => {
                        self.handoff
                            .bind(&self.link, self.endpoint.as_ref().expect("agent endpoint"));
                    }
                    Incoming::Message(env)
                        if !self.handoff.sealed()
                            && env.from() == self.config.router_addr
                            && env.source_session() == self.session =>
                    {
                        let method = env.method();
                        if method == ASSIGN_NODE_SPEC.id() {
                            if let Ok(cmd) = env.take(&ASSIGN_NODE_SPEC)
                                && cmd.node_id == node_id
                                && cmd.assignment.generation > last_generation
                                && cmd.incarnation == incarnation
                            {
                                requested_exit = false;
                                pending_assignment = Some(cmd.assignment);
                            }
                        } else if method == STOP_WORKLOAD.id() {
                            if let Ok(msg) = env.take(&STOP_WORKLOAD)
                                && msg.node_id == node_id
                                && msg.incarnation == incarnation
                                && msg.generation >= last_generation
                            {
                                if keel_router::wire::StopWorkloadMsg::requests_exit(&msg.reason) {
                                    self.observe(AgentEvent::ExitPending);
                                }
                                last_generation = msg.generation;
                                if !self.send_workload_stopped(
                                    node_id,
                                    incarnation,
                                    msg.generation,
                                    termination,
                                ) {
                                    break;
                                }
                            }
                        } else if method == SHUTDOWN_NODE.id() {
                            if let Ok(msg) = env.take(&SHUTDOWN_NODE)
                                && msg.node_id == node_id
                                && msg.incarnation == incarnation
                                && msg.generation == last_generation
                            {
                                self.observe(AgentEvent::Shutdown {
                                    timed_out: msg.reason
                                        == keel_router::wire::ShutdownNodeMsg::STOP_TIMEOUT,
                                });
                                return Ok(());
                            }
                        } else if method == FENCE_NODE.id()
                            && let Ok(msg) = env.take(&FENCE_NODE)
                            && msg.node_id == node_id
                            && msg.incarnation == incarnation
                        {
                            self.observe(AgentEvent::Fenced);
                            break;
                        }
                    }
                    Incoming::Peer(PeerEvent::Down { peer, session, .. })
                        if peer == self.config.router_addr.peer
                            && self.session.is_some_and(|s| s.0 == session) =>
                    {
                        break;
                    }
                    _ => {}
                }
            }
            if !termination.expired() {
                self.observe(AgentEvent::Disconnected);
            }
        }

        Ok(())
    }

    fn handshake_hello(
        &mut self,
        incarnation: IncarnationId,
        await_controller: bool,
        termination: &Termination,
    ) -> HelloOutcome {
        while !termination.requested() {
            if !self.link_driven_externally {
                self.link.poll();
            }
            self.session = self.link.session(self.config.router_addr.peer);
            let req = NodeHelloReq {
                await_controller,
                node_name: self.config.node_name.clone(),
                proc_name: self.link.name().to_string(),
                control_ep: self.config.control_ep.clone(),
                link_addr: self.config.link_addr.clone(),
                transport_peer_addr: self.config.transport_peer_addr.clone(),
                incarnation,
                labels: self.config.labels.clone(),
                role_hint: self.config.role_hint.clone(),
                inventory: self.config.inventory.clone(),
            };

            let call_res = self.endpoint().call(
                self.config.router_addr,
                &NODE_HELLO,
                req,
                CallOpts {
                    prio: Prio::Normal,
                    flush: Flush::Now,
                    deadline: Some(Instant::now() + self.config.rpc_timeout),
                },
            );

            let call_id = match call_res {
                Ok(id) => id,
                Err(_) => {
                    if self.sleep_with_shutdown(self.config.hello_retry_backoff, termination) {
                        return HelloOutcome::Shutdown;
                    }
                    continue;
                }
            };

            while !termination.requested() {
                let Some(ev) = self.poll_or_wait(STANDBY_WAIT_SLICE) else {
                    continue;
                };
                if let Incoming::Reply { call, result } = ev
                    && call == call_id
                {
                    if self.link.session(self.config.router_addr.peer) != self.session {
                        break;
                    }
                    match result.and_then(|body| body.take(&NODE_HELLO)) {
                        Ok(reply) if reply.incarnation == incarnation => {
                            return HelloOutcome::Connected(Box::new(reply));
                        }
                        Err(keel_link::Error::Rejected(keel_router::wire::OBSOLETE_ASSIGNMENT)) => {
                            return HelloOutcome::Retired;
                        }
                        Err(keel_link::Error::Rejected(NODE_ADMISSION_REJECTED)) => {
                            return HelloOutcome::Rejected;
                        }
                        _ => break,
                    }
                }
            }
            if termination.requested() {
                self.endpoint().cancel(call_id);
                return HelloOutcome::Shutdown;
            }
            if self.sleep_with_shutdown(self.config.hello_retry_backoff, termination) {
                return HelloOutcome::Shutdown;
            }
        }
        HelloOutcome::Shutdown
    }

    /// Keep the control mailbox intact while retrying a full urgent queue.
    /// Failure ends this session so the next hello reconciles ownership.
    fn send_workload_stopped(
        &self,
        node_id: NodeId,
        incarnation: IncarnationId,
        generation: u64,
        termination: &Termination,
    ) -> bool {
        let deadline = Instant::now() + self.config.rpc_timeout;
        loop {
            if self.link.session(self.config.router_addr.peer) != self.session {
                return false;
            }
            let result = self.endpoint().send(
                self.config.router_addr,
                &WORKLOAD_STOPPED,
                WorkloadStoppedMsg {
                    node_id,
                    incarnation,
                    generation,
                },
                SendOpts {
                    prio: Prio::Urgent,
                    flush: Flush::Now,
                },
            );
            if !self.link_driven_externally {
                self.link.poll();
            }
            match result {
                Ok(()) => return true,
                Err(keel_link::Error::Full)
                    if Instant::now() < deadline && !termination.expired() =>
                {
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(_) => {
                    keel_observability::Event::new("node", "workload.stop_report_failed")
                        .num("node", node_id.0.into())
                        .num("incarnation", incarnation.0)
                        .num("assignment_generation", generation)
                        .error()
                        .emit();
                    return false;
                }
            }
        }
    }

    fn poll_or_wait(&mut self, slice: Duration) -> Option<Incoming> {
        if self.link_driven_externally {
            return self
                .endpoint
                .as_mut()
                .expect("agent endpoint")
                .poll_timeout(Some(slice));
        }
        self.link.poll();
        if let Some(ev) = self.endpoint.as_mut().expect("agent endpoint").poll() {
            return Some(ev);
        }
        let start = Instant::now();
        let worked = self.link.poll_wait(Some(slice));
        if worked > 0 {
            return self.endpoint.as_mut().expect("agent endpoint").poll();
        }
        // When an external LinkSource owns Link::poll_wait, poll_wait returns immediately;
        // sleep on the endpoint's mailbox eventfd instead of busy-spinning.
        let elapsed = start.elapsed();
        if elapsed < slice {
            let remaining = slice - elapsed;
            return self
                .endpoint
                .as_mut()
                .expect("agent endpoint")
                .poll_timeout(Some(remaining));
        }
        self.endpoint.as_mut().expect("agent endpoint").poll()
    }

    pub(super) fn sleep_with_shutdown(&mut self, dur: Duration, termination: &Termination) -> bool {
        let deadline = Instant::now() + dur;
        while !termination.requested() {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let _ = self.poll_or_wait((deadline - now).min(STANDBY_WAIT_SLICE));
        }
        true
    }
}

fn mint_incarnation(prev: IncarnationId) -> IncarnationId {
    let now_nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |d| d.as_nanos() as u64)
        .max(1);
    if now_nanos <= prev.0 {
        IncarnationId(prev.0.saturating_add(1).max(1))
    } else {
        IncarnationId(now_nanos)
    }
}
