use super::*;
pub(super) fn run_managed_node<D: Deployment>(
    cfg: NodeConfig<D>,
    control: &Control,
) -> Result<(), String> {
    let (execution, topology) = execution::configure_node::<D>(
        &cfg.affinity,
        &cfg.hardware.cuda_devices,
        &["keel-node-link", "keel-node-agent", "node-preprocess"],
        cfg.node.worker_threads.max(1),
    )?;
    let node_name = cfg.node.name.clone();
    let inventory = cfg.build_inventory()?;
    let open_transport = {
        let cpus = execution.transport();
        let name = node_name.clone();
        let enable_rdma = cfg.hardware.enable_rdma;
        let nics = cfg.hardware.rdma_nics.clone();
        let rdma = cfg.hardware.use_gpudirect();
        move |addr: Option<&str>| -> Result<_, String> {
            let (fabric, bound) = keel_node::connect::build_fabric(
                cpus.clone(),
                &name,
                addr,
                enable_rdma,
                &nics,
                rdma,
            )?;
            let layouts = Arc::new(Layouts::default());
            D::register_transfers(&layouts)?;
            Ok((fabric, layouts, bound))
        }
    };
    let (fabric, layouts, transport_peer_addr) =
        open_transport(cfg.node.transport_addr.as_deref())?;
    let mt_pool = execution.pool(true)?;
    let stream_lane = mt_pool.lane("stream").unwrap();

    let listen = match cfg.node.link_listen.as_deref() {
        Some(raw) => {
            LinkAddr::from_str(raw).map_err(|e| format!("invalid node.link_listen '{raw}': {e}"))?
        }
        None => LinkAddr::from_str("tcp:127.0.0.1:0").unwrap(),
    };
    let link = Link::new_runtime(LinkConfig {
        name: node_name.clone(),
        listen: Some(listen),
        session_timeout: Duration::from_secs(cfg.node.link_session_timeout_secs.get().into()),
        ..LinkConfig::default()
    })
    .map_err(|e| format!("create node Link: {e}"))?;
    let advertised_link_addr = cfg
        .node
        .link_advertise
        .clone()
        .or_else(|| link.local_addr().map(|a| a.to_string()));
    let router_addr = dial_router(&link, &cfg.node.master, &cfg.node.router_ep)?;
    let collector = keel_telemetry::CollectorRoute::from(router_addr);

    let observations = control.observe(|| {
        let _affinity = execution.observation_scope().ok();
        observability::remote_routed(&link, collector.clone(), cfg.observability.clone())
    })?;
    let mut agent_cfg =
        NodeAgentConfig::new(node_name.clone(), router_addr, transport_peer_addr.clone());
    agent_cfg.control_ep = cfg.node.control_ep.clone();
    agent_cfg.link_addr = advertised_link_addr.clone();
    agent_cfg.inventory = inventory;
    agent_cfg.labels = cfg.node.labels.clone();
    agent_cfg.role_hint = cfg.node.role_hint.clone();
    agent_cfg.heartbeat_interval = Duration::from_millis(cfg.node.heartbeat_interval_ms);
    agent_cfg.stream_config = default_stream_config();
    agent_cfg.tier_aware_stream = true;
    agent_cfg.on_disconnect = cfg.node.lifecycle.on_disconnect;
    agent_cfg.exit_on_kv_loss = cfg.node.lifecycle.exit_on_kv_loss;
    agent_cfg.shutdown_timeout = cfg.node.lifecycle.timeout();

    let factory = Arc::new(NodeWorkloads::new(
        control.hooks.clone(),
        control.speculation,
        execution.clone(),
        cfg.hardware.clone(),
        cfg.affinity.clone(),
        topology,
        transport_peer_addr.clone(),
        advertised_link_addr.clone(),
        cfg.node.worker_threads,
        cfg.constraint_pool,
    ));
    let bound_addr = transport_peer_addr.clone();
    let agent = NodeAgent::new(
        agent_cfg,
        link.clone(),
        fabric,
        layouts,
        mt_pool,
        stream_lane,
        factory,
    )
    .map_err(|e| format!("create NodeAgent: {e}"))?
    .with_router_change(move |router| collector.redirect(router))
    .with_assignment_transport(move || {
        // Port zero is resolved once. A node keeps the endpoint from NODE_HELLO.
        let (fabric, layouts, _) = open_transport(Some(&bound_addr))?;
        Ok((fabric, layouts))
    })
    .with_loop_configs(
        execution.loop_config(0, false),
        execution.loop_config(1, true),
    );

    eprintln!(
        "{} [node]: name={node_name} master={} link={} transport={transport_peer_addr} role_hint={}",
        D::COMMAND,
        cfg.node.master,
        advertised_link_addr.as_deref().unwrap_or("-"),
        cfg.node.role_hint.as_deref().unwrap_or("auto")
    );

    let hooks = &control.hooks;
    let reserve = Duration::from_secs(cfg.node.lifecycle.shutdown_hook_reserve_secs);
    let deadline = Arc::new(std::sync::OnceLock::new());
    let mut agent = agent.with_shutdown_deadline(deadline.clone());
    if hooks.enabled() {
        agent = agent.with_observer(hooks.clone());
    }
    let ready = agent.registration_probe();
    let start = |stop| {
        agent.run_with_startup(stop, || {
            control.bound(
                BoundEndpoints {
                    link: link.local_addr(),
                    ..Default::default()
                },
                ready,
            );
        })
    };
    // Keep the reactor driving transfers while ordered stop callbacks execute.
    let run_res = if hooks.enabled() {
        let local_stop = Arc::new(AtomicBool::new(false));
        let (done, rx) = std_mpsc::channel::<()>();
        let signal = control.shutdown.clone();
        let hooks = hooks.clone();
        let flag = local_stop.clone();
        let relay = thread::Builder::new()
            .name("keel-stop".into())
            .spawn(move || {
                while !signal.is_requested() {
                    if !matches!(
                        rx.recv_timeout(Duration::from_millis(10)),
                        Err(std_mpsc::RecvTimeoutError::Timeout)
                    ) {
                        return;
                    }
                }
                let end = hooks.stop_deadline();
                let _ = deadline.set(end.checked_sub(reserve).unwrap_or(end));
                hooks.begin_stop(signal.reason());
                flag.store(true, Ordering::Release);
            })
            .map_err(|e| format!("start shutdown relay: {e}"))?;
        let result = start(local_stop);
        drop(done);
        relay.join().map_err(|_| "shutdown relay panicked")?;
        result
    } else {
        start(control.stop_flag())
    };
    drop(observations);
    link.close();
    run_res.map_err(|e| format!("NodeAgent error: {e}"))
}
