//! One assignment owns the runtime until teardown returns the agent endpoint.
use super::*;

impl NodeAgent {
    pub(super) fn run_active_workload(
        &mut self,
        node_id: NodeId,
        incarnation: IncarnationId,
        generation: u64,
        workload: BuiltNodeWorkload,
        termination: &Termination,
    ) -> Result<ActiveRunOutcome, NodeError> {
        let BuiltNodeWorkload {
            request_replicas,
            options,
            replicas,
            host_pools,
            frontier_pools,
            storage_pools,
            preprocess_info,
            output_factory,
            guard,
        } = workload;

        let mut master_cfg = NodeMasterConfig::new(
            self.config.router_addr,
            self.config.transport_peer_addr.clone(),
        );
        master_cfg.control_ep = self.config.control_ep.clone();
        master_cfg.link_addr = self.config.link_addr.clone();
        master_cfg.host_mem_bytes = self.config.inventory.host_mem_bytes;
        master_cfg.heartbeat_interval = self.config.heartbeat_interval;
        master_cfg.stream_config = self.config.stream_config;
        master_cfg.tier_aware_stream = self.config.tier_aware_stream;
        master_cfg.tier_stream_configs = self.config.tier_stream_configs.clone();
        master_cfg.preprocess_info = preprocess_info;
        master_cfg.preprocess_ep = master_cfg
            .preprocess_info
            .as_ref()
            .map(|info| info.ep_name.clone())
            .unwrap_or_else(|| self.config.preprocess_ep.clone());
        master_cfg.rpc_timeout = self.config.rpc_timeout;
        master_cfg.max_outbound_pending_frames = options
            .max_outbound_pending_frames
            .unwrap_or(self.config.max_outbound_pending_frames);
        master_cfg.max_outbound_pending_bytes = options
            .max_outbound_pending_bytes
            .unwrap_or(self.config.max_outbound_pending_bytes);
        master_cfg.node_id = Some(node_id);
        master_cfg.incarnation = incarnation;
        master_cfg.assignment_generation = generation;

        let endpoint = self
            .endpoint
            .take()
            .expect("agent endpoint present before creating NodeMaster");

        let transport = self.transport.as_ref().expect("assignment transport");
        let mut master = NodeMaster::new(
            master_cfg,
            self.link.clone(),
            endpoint,
            transport.fabric.clone(),
            transport.layouts.clone(),
            &self.pool,
            self.stream_lane.clone(),
            output_factory,
            host_pools,
            replicas,
        )?;

        master.observer = self.observer.clone();
        if let Err(err) = master.add_request_group(request_replicas) {
            self.endpoint = Some(master.into_endpoint());
            drop(guard);
            return Err(err);
        }
        master.set_preprocess_tuning(options.preprocess_tuning);
        master.preprocess_drain = options.preprocess_drain;
        if let Some(provider) = options.preprocess_load {
            master.set_preprocess_load_provider(provider);
        }

        for frontier in frontier_pools {
            if let Err(err) = master.attach_frontier_pool(frontier) {
                self.endpoint = Some(master.into_endpoint());
                drop(guard);
                return Err(err);
            }
        }
        for storage in storage_pools {
            if let Err(err) = master.attach_storage_pool(storage) {
                self.endpoint = Some(master.into_endpoint());
                drop(guard);
                return Err(err);
            }
        }

        if options.members.iter().any(|p| p.check().is_err()) {
            self.endpoint = Some(master.into_endpoint());
            return Ok(ActiveRunOutcome::MemberExited);
        }
        let disconnected = self.link.session(self.config.router_addr.peer) != self.session;
        if disconnected || termination.requested() {
            self.endpoint = Some(master.into_endpoint());
            drop(guard);
            return Ok(if disconnected {
                ActiveRunOutcome::Rehandshake
            } else {
                ActiveRunOutcome::StopWorkload
            });
        }

        // Emit FABRIC_LISTENING only after NodeMaster construction, pool
        // attachments, and member liveness checks succeed so peers do not
        // preconnect to a workload that aborts before registering.
        master.notify_fabric_listening(node_id, incarnation, generation);
        if let Err(err) = master.start_register_or_defer() {
            let endpoint = master.into_endpoint();
            self.endpoint = Some(endpoint);
            drop(guard);
            return match err {
                NodeError::Link(keel_link::Error::NoRoute | keel_link::Error::PeerLost) => {
                    Ok(ActiveRunOutcome::Rehandshake)
                }
                other => Err(other),
            };
        }

        master.handoff = std::mem::take(&mut self.handoff);
        master.chunk_migration = options.chunk_migration;
        let rt = Runtime::builder()
            .add_loop(self.agent_loop.clone())
            .build()
            .map_err(|e| NodeError::Registration(format!("build runtime loop failed: {e}")))?;
        let loop_handle = rt.loop_handle(LoopId(0));

        // Drive Link on this loop only when no external LinkSource owns it.
        let link_handle = if self.link_driven_externally {
            None
        } else {
            self.link
                .runtime_source(|_, _| Flow::Idle)
                .ok()
                .map(|src| loop_handle.attach(src))
        };

        let poll_link = !self.link_driven_externally && link_handle.is_none();
        let (done_tx, done_rx) = oneshot::channel();
        let master_handle = loop_handle.attach(AgentMasterSource {
            inner: Some(NodeMasterSource::new(master)),
            exit_on_kv_loss: self.config.exit_on_kv_loss,
            termination: termination.clone(),
            poll_link,
            members: options.members,
            probe_at: Instant::now(),
            member_exited: false,
            done_tx: Some(done_tx),
        });

        let master_opt = rt
            .block_on(LoopId(0), async {
                if let Some(lh) = &link_handle {
                    lh.attached().await?;
                }
                master_handle.attached().await?;
                Ok::<_, keel_runtime::SourceError>(done_rx.await.ok())
            })
            .map_err(|e| NodeError::Registration(format!("node agent runtime failed: {e}")))?;

        master_handle.detach();
        if let Some(lh) = link_handle {
            lh.detach();
        }
        rt.shutdown();

        let (mut master, member_exited) = master_opt
            .map_err(|e| NodeError::Registration(format!("attach workload failed: {e}")))?
            .ok_or_else(|| {
                NodeError::Registration("workload ended without returning its node".into())
            })?;
        self.config.router_addr = master.config().router_addr;
        self.session = master.router_session;
        self.handoff = std::mem::take(&mut master.handoff);
        let transport_lost = master.terminate_fenced_worker(self.config.exit_on_kv_loss);
        let signal = master.take_lifecycle_signal();
        let reg_err = master.registration_error().map(str::to_owned);
        if reg_err.is_some() {
            self.observe(AgentEvent::Failed);
        }
        if let Some(NodeLifecycleSignal::StopWorkload { reason, .. }) = &signal
            && keel_router::wire::StopWorkloadMsg::requests_exit(reason)
        {
            self.observe(AgentEvent::ExitPending);
        }
        match &signal {
            Some(NodeLifecycleSignal::Reassign(_)) => self.observe(AgentEvent::Reassigning),
            Some(NodeLifecycleSignal::Fenced { .. }) => self.observe(AgentEvent::Fenced),
            Some(NodeLifecycleSignal::RouterDisconnected) => self.observe(AgentEvent::SessionLost),
            _ => {}
        }
        if let Some(NodeLifecycleSignal::Shutdown { reason }) = &signal {
            self.observe(AgentEvent::Shutdown {
                timed_out: reason == keel_router::wire::ShutdownNodeMsg::STOP_TIMEOUT,
            });
        }
        let forced = match &signal {
            Some(NodeLifecycleSignal::StopWorkload { reason, .. }) => {
                keel_router::wire::StopWorkloadMsg::forced(reason)
            }
            _ => false,
        };
        self.observe(AgentEvent::Stopping {
            forced,
            quarantined: master.kv_access_lost(),
        });

        // Tear down replicas & clean Layouts while keeping `control_ep` continuously bound,
        // then drop per-assignment RAII guards (e.g. PreprocessWorker) before signaling Router.
        // Never send a normal stop receipt or deregister memory on a quarantined transport:
        // terminate engine subprocesses and abandon `master` so a wedged RDMA rail
        // cannot deadlock teardown before process exit.
        let teardown_start = Instant::now();
        if transport_lost {
            master.abandon_for_exit();
            // Do not drop `PreprocessRuntimeGuard`: its SharedChunkStore holds
            // host Regions whose Drop would call `deregisterMem()` on the wedged rail.
            std::mem::forget(guard);
            keel_observability::Event::new("node", "workload.torn_down")
                .num("node", node_id.0.into())
                .num("incarnation", incarnation.0)
                .num("assignment_generation", generation)
                .duration("duration_us", teardown_start.elapsed())
                .emit();
            return Ok(ActiveRunOutcome::TransportLost);
        }
        let endpoint = master.into_endpoint();
        self.endpoint = Some(endpoint);
        drop(guard);
        keel_observability::Event::new("node", "workload.torn_down")
            .num("node", node_id.0.into())
            .num("incarnation", incarnation.0)
            .num("assignment_generation", generation)
            .duration("duration_us", teardown_start.elapsed())
            .emit();
        // The leader can exit before our STOP arrives. Acknowledge the exact
        // assignment so the router can complete a barrier or fail the group.
        if member_exited && signal.is_none() {
            return Ok(ActiveRunOutcome::MemberExited);
        }
        if termination.requested()
            && !matches!(signal, Some(NodeLifecycleSignal::StopWorkload { .. }))
        {
            return Ok(ActiveRunOutcome::Shutdown);
        }

        match signal {
            Some(NodeLifecycleSignal::Shutdown { .. }) => Ok(ActiveRunOutcome::Shutdown),
            Some(NodeLifecycleSignal::Fenced { .. }) => Ok(ActiveRunOutcome::Rehandshake),
            Some(NodeLifecycleSignal::RouterDisconnected) => Ok(ActiveRunOutcome::Rehandshake),
            Some(NodeLifecycleSignal::StopWorkload { .. }) => Ok(ActiveRunOutcome::StopWorkload),
            Some(NodeLifecycleSignal::Reassign(next)) => {
                Ok(ActiveRunOutcome::Reassign(Box::new(next)))
            }
            None => {
                if let Some(err) = reg_err {
                    eprintln!(
                        "keel-node: node.registration_failed (node={} incarnation={} gen={}): {err}",
                        node_id.0, incarnation.0, generation,
                    );
                    keel_observability::Event::new("node", "node.registration_failed")
                        .num("node", node_id.0.into())
                        .num("incarnation", incarnation.0)
                        .num("assignment_generation", generation)
                        .text("error", &err)
                        .error()
                        .emit();
                    let _ = self.sleep_with_shutdown(self.config.hello_retry_backoff, termination);
                }
                Ok(ActiveRunOutcome::Rehandshake)
            }
        }
    }
}
struct AgentMasterSource {
    inner: Option<NodeMasterSource>,
    exit_on_kv_loss: bool,
    termination: Termination,
    poll_link: bool,
    members: Vec<keel_engine_protocol::client::MemberProcess>,
    probe_at: Instant,
    member_exited: bool,
    done_tx: Option<oneshot::Sender<(NodeMaster, bool)>>,
}

impl Source for AgentMasterSource {
    fn name(&self) -> &str {
        "keel-node-agent-master"
    }

    fn attach(&mut self, reg: &mut Registrar<'_>) -> io::Result<()> {
        if let Some(inner) = self.inner.as_mut() {
            inner.attach(reg)?;
        }
        reg.set_deadline(reg.now() + SHUTDOWN_POLL_INTERVAL);
        Ok(())
    }

    fn drive(&mut self, cx: &mut Cx<'_>) -> Flow {
        let Some(inner) = self.inner.as_mut() else {
            return Flow::Done;
        };
        if inner.inner_mut().end_stale_session() {
            return Flow::Done;
        }
        if let Some(remaining) = self.termination.remaining() {
            if remaining.is_zero() || inner.inner().kv_access_lost() {
                return Flow::Done;
            }
            inner.inner_mut().request_shutdown(remaining);
        }
        if self.poll_link {
            inner.inner().link().poll();
        }
        let flow = inner.drive(cx);
        let master = inner.inner();
        let reg_failed = !master.is_registered() && master.registration_error().is_some();
        if master.lifecycle_signal().is_some()
            || reg_failed
            || master.terminate_fenced_worker(self.exit_on_kv_loss)
        {
            return Flow::Done;
        }
        if !self.members.is_empty() && Instant::now() >= self.probe_at {
            self.probe_at = Instant::now() + SHUTDOWN_POLL_INTERVAL;
            for member in &self.members {
                if let Err(err) = member.check() {
                    eprintln!("keel-node: {err}");
                    self.member_exited = true;
                    return Flow::Done;
                }
            }
        }
        let shutdown_check = Instant::now()
            + self
                .termination
                .remaining()
                .map_or(SHUTDOWN_POLL_INTERVAL, |left| {
                    SHUTDOWN_POLL_INTERVAL.min(left)
                });
        cx.set_earlier_deadline(shutdown_check);
        flow
    }

    fn detach(&mut self, reg: &mut Registrar<'_>) {
        if let Some(mut inner) = self.inner.take() {
            inner.detach(reg);
            if let Some(tx) = self.done_tx.take() {
                let _ = tx.send((inner.into_inner(), self.member_exited));
            }
        }
    }
}
