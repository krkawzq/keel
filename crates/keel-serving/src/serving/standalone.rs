use super::*;
pub(super) fn run_router<D: Deployment>(
    cfg: StandaloneConfig<D>,
    control: &Control,
) -> Result<(), String> {
    let execution = execution::configure(&["router-loop"], 0, false, false, false)?;
    let listen = cfg
        .link_listen
        .clone()
        .unwrap_or_else(|| LinkAddr::from_str("tcp:0.0.0.0:9000").unwrap());
    let proc_name = cfg.proc_name.clone().unwrap_or_else(|| "router".into());

    let link = Link::new_runtime(LinkConfig {
        name: proc_name.clone(),
        listen: Some(listen.clone()),
        ..LinkConfig::default()
    })
    .map_err(|e| format!("create router Link: {e}"))?;
    let observations = control.observe(|| observability::local(&proc_name))?;
    let receiver = (observations.is_some() && keel_observability::enabled())
        .then(|| keel_telemetry::master(&link))
        .transpose()?;
    let bound_addr = link.local_addr().unwrap_or(listen);
    let router_ep = link
        .endpoint(&cfg.router_ep, EndpointOpts::default())
        .map_err(|e| format!("create router endpoint: {e}"))?;
    let (router_policy, router_cfg, prefill_assembly) = build_router_policy_and_config(&cfg);
    let mut router = assemble_router::<D>(
        cfg.model_id_explicit.then_some(cfg.model_id.as_str()),
        &cfg.qos,
        router_policy,
        router_cfg,
        prefill_assembly,
    )?;
    router.set_require_compiled_constraints(cfg.require_compiled_constraints);
    let router_svc = RouterEndpoint::new(router, link.clone(), router_ep);

    let rt = execution.runtime()?;
    let loop_handle = rt.loops().next().unwrap().clone();
    let link_source = link
        .runtime_source(|_, _| Flow::Idle)
        .map_err(|e| format!("link runtime_source: {e}"))?;
    let link_handle = attach_service(&loop_handle, link_source)?;
    let (router_handle, usage_drain) = attach_router(&loop_handle, router_svc, &cfg.qos)?;

    eprintln!(
        "{} [router]: proc={proc_name} ep={} listening on {bound_addr} min_gather_tokens={} min_frontier_branch_tokens={} handoff_lead=({},{}) prefill_cost_exponent={}",
        D::COMMAND,
        cfg.router_ep,
        cfg.min_gather_tokens,
        cfg.min_frontier_branch_tokens,
        cfg.handoff_select_lead_steps,
        cfg.handoff_transfer_lead_steps,
        cfg.prefill.cost_exponent,
    );
    control.bound(
        BoundEndpoints {
            link: Some(bound_addr),
            ..Default::default()
        },
        || true,
    );
    let termination = wait_for_shutdown(
        control,
        &[
            ("link", Some(&link_handle)),
            ("router", Some(&router_handle)),
        ],
        &[],
    );
    eprintln!("{} [router]: shutting down", D::COMMAND);

    let termination = save_history(
        termination,
        &router_handle,
        usage_drain,
        control.remaining(cfg.drain_timeout),
    );
    router_handle.detach();
    drop(receiver);
    drop(observations);
    link_handle.detach();
    link.close();
    rt.shutdown();
    execution.report(&rt);
    termination
}

pub(super) fn run_gateway<D: Deployment>(
    cfg: StandaloneConfig<D>,
    control: &Control,
) -> Result<(), String> {
    run_gateway_with_affinity(cfg, control, None, Default::default(), false)
}

fn run_gateway_with_affinity<D: Deployment>(
    cfg: StandaloneConfig<D>,
    control: &Control,
    affinity: Option<&keel_runtime::affinity::CpuAffinityConfig>,
    recording: keel_observability::Config,
    trust_traceparent: bool,
) -> Result<(), String> {
    let workers = if cfg.with_preprocess {
        cfg.worker_threads
    } else {
        0
    };
    let execution = match affinity {
        Some(aff) => execution::configure_gateway(
            D::COMMAND,
            aff,
            &["gateway-cluster", "gateway-http"],
            workers,
            cfg.with_preprocess,
        )?,
        None => execution::configure(
            &["gateway-cluster", "gateway-http"],
            workers,
            false,
            cfg.with_preprocess,
            false,
        )?,
    };
    let proc_name = cfg.proc_name.clone().unwrap_or_else(|| "gateway".into());
    let listen = cfg
        .link_listen
        .clone()
        .unwrap_or_else(|| LinkAddr::from_str("tcp:127.0.0.1:0").unwrap());
    let link = Link::new_runtime(LinkConfig {
        name: proc_name.clone(),
        listen: Some(listen),
        ..LinkConfig::default()
    })
    .map_err(|e| format!("create gateway Link: {e}"))?;
    let advertised_link_addr = cfg
        .link_advertise
        .clone()
        .or_else(|| link.local_addr().map(|a| a.to_string()));
    let router_addr = dial_router(&link, &cfg.router_peer, &cfg.router_ep)?;

    let observations = control.observe(|| {
        let _affinity = execution.observation_scope().ok();
        observability::remote(&link, router_addr, recording)
    })?;
    let gw_ep = link
        .endpoint("gateway", EndpointOpts::default())
        .map_err(|e| format!("create gateway endpoint: {e}"))?;
    let (mut mux, mux_source) = ResponseStreamMux::new(link.clone(), gw_ep);
    if let Some(ref addr) = advertised_link_addr {
        mux = mux.with_link_addr(addr.clone());
    }
    let mut router_bridge = RouterBridge::new(mux, router_addr, Duration::from_secs(30));
    if let Some(ref addr) = advertised_link_addr {
        router_bridge = router_bridge.with_link_addr(addr.clone());
    }

    let mut gw_handler = GenerationGatewayHandler::from_router(
        GenerationGatewayConfig::new(vec![cfg.model_id.clone()], TierId::new(cfg.tier.as_str())),
        Arc::new(ReqIdGenerator::new(cfg.gateway_id)),
        router_bridge,
    );
    if cfg.fixed_preprocess {
        gw_handler = gw_handler.with_fixed_worker(WorkerTarget {
            proc_name: proc_name.clone(),
            ep_name: cfg.preprocess_ep.clone(),
        });
    }
    let gw_handler = Arc::new(gw_handler);

    let ready = Arc::new(AtomicBool::new(false));
    let ready_check = ready.clone();
    let http_server = HttpServer::bind(HttpConfig {
        trust_traceparent,
        admission: cfg.admission.http.clone(),
        bind: cfg.bind,
        ..HttpConfig::default()
    })
    .map_err(|e| format!("bind HTTP server on {}: {e}", cfg.bind))?
    .with_sse_extension(D::sse_extension()?)
    .with_readiness_check(move || ready_check.load(Ordering::Acquire));
    let local_addr = http_server.local_addr();

    let rt = execution.runtime()?;
    let mut loops = rt.loops();
    let cluster_loop = loops.next().unwrap().clone();
    let http_loop = loops.next().unwrap().clone();

    let link_source = link
        .runtime_source(|_, _| Flow::Idle)
        .map_err(|e| format!("link runtime_source: {e}"))?;
    let link_handle = attach_service(&cluster_loop, link_source)?;

    let mut _loaded_model: Option<LoadedModel<D>> = None;
    let mut pp_handler_for_sync: Option<Arc<ModelPreprocessor<D::Model>>> = None;
    let mut pp_handle: Option<SourceHandle> = None;
    let mut node_entry: Option<NodeControl> = None;

    if cfg.with_preprocess {
        let loaded = load_model(&cfg)?;
        let mt_pool = execution.pool(false)?;
        let stream_lane = mt_pool.lane("stream").unwrap();
        let fabric_info =
            (cfg.chunk_cache_bytes > 0 || !cfg.fixed_preprocess || cfg.constraint_pool.is_some())
                .then(|| {
                    build_fabric(
                        execution.transport(),
                        &proc_name,
                        cfg.transport_addr.as_deref(),
                        cfg.enable_rdma,
                        &cfg.rdma_nics,
                        cfg.gpu_direct_rdma,
                    )
                })
                .transpose()?;
        let worker = WorkerPlan::cli(&cfg).build::<D>(
            &loaded.model,
            D::initial_domain(&loaded.model, cfg.page_tokens),
            WorkerHost {
                link: &link,
                router: router_addr,
                advertised: advertised_link_addr.as_deref(),
                transport: fabric_info.as_ref().map(|(f, addr)| (f, addr.as_str())),
                pool: &mt_pool,
            },
        )?;
        pp_handler_for_sync = Some(worker.handler);
        pp_handle = Some(attach_service(&cluster_loop, worker.source)?);

        if !cfg.fixed_preprocess {
            let (fabric, transport_peer_addr) =
                fabric_info.expect("fabric initialized when gateway registers as preprocess node");
            let layouts = Arc::new(Layouts::default());
            D::register_transfers(&layouts)?;
            let ctrl_ep = link
                .endpoint("gateway-node", EndpointOpts::default())
                .map_err(|e| format!("create gateway node control endpoint: {e}"))?;
            let output_factory: Arc<dyn StreamOutputFactory> =
                D::output_factory(loaded.model.clone());
            let mut node = NodeMaster::new(
                NodeMasterConfig {
                    control_ep: "gateway-node".into(),
                    link_addr: advertised_link_addr.clone(),
                    stream_config: default_stream_config(),
                    tier_aware_stream: true,
                    preprocess_info: Some(worker.info),
                    preprocess_ep: cfg.preprocess_ep.clone(),
                    max_outbound_pending_frames: cfg.max_outbound_pending_frames,
                    max_outbound_pending_bytes: cfg.max_outbound_pending_bytes,
                    ..NodeMasterConfig::new(router_addr, transport_peer_addr)
                },
                link.clone(),
                ctrl_ep,
                fabric,
                layouts,
                &mt_pool,
                stream_lane,
                output_factory,
                Vec::new(),
                Vec::new(),
            )
            .map_err(|e| format!("create gateway preprocess NodeMaster: {e}"))?;
            node.set_preprocess_load_provider(worker.load);
            node.start_register_or_defer()
                .map_err(|e| format!("register gateway preprocess node: {e}"))?;
            node_entry = Some(NodeControl::attach(&cluster_loop, node)?);
        }
        _loaded_model = Some(loaded);
    }

    let mux_handle = attach_service(&http_loop, mux_source)?;
    let probe_handle = spawn_cluster_info_probe::<D>(
        &http_loop,
        &gw_handler,
        cfg.model_id.clone(),
        TierId::new(cfg.tier.as_str()),
        cfg.fixed_preprocess,
        ready.clone(),
        pp_handler_for_sync,
    );

    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let (http_done_tx, http_done_rx) = std_mpsc::channel::<()>();
    let srv_handle = http_loop.spawn_local(move || async move {
        let _ = http_server
            .serve(
                gw_handler,
                Box::pin(async move {
                    let _ = stop_rx.await;
                }),
            )
            .await;
        let _ = http_done_tx.send(());
    });

    eprintln!(
        "{} [gateway]: http://{local_addr} model={} link={} router={}",
        D::COMMAND,
        cfg.model_id,
        advertised_link_addr.as_deref().unwrap_or("-"),
        cfg.router_peer
    );
    let route = ready.clone();
    control.bound(
        BoundEndpoints {
            link: link.local_addr(),
            http: Some(local_addr),
            ..Default::default()
        },
        move || route.load(Ordering::Acquire),
    );
    let termination = wait_for_shutdown(
        control,
        &[
            ("link", Some(&link_handle)),
            ("mux", Some(&mux_handle)),
            ("preprocess", pp_handle.as_ref()),
            ("node", node_entry.as_ref().map(|n| n.handle())),
        ],
        &[Some(&srv_handle)],
    );
    eprintln!("{} [gateway]: shutting down", D::COMMAND);

    ready.store(false, Ordering::Release);
    let _ = stop_tx.send(());
    if http_done_rx
        .recv_timeout(control.remaining(cfg.drain_timeout + Duration::from_secs(2)))
        .is_err()
    {
        control.hooks.data.lock().outcome = Some(crate::hooks::Outcome::Interrupted);
    }
    drop(srv_handle);
    probe_handle.stop(Duration::from_secs(2));

    if let Some(ctrl) = node_entry {
        control.drain_node(&ctrl, cfg.drain_timeout);
        drop(ctrl);
    }
    mux_handle.detach();
    if let Some(h) = pp_handle {
        h.detach();
    }
    drop(observations);
    link_handle.detach();
    link.close();
    rt.shutdown();
    execution.report(&rt);
    termination
}

pub(super) fn run_node<D: Deployment>(
    cfg: StandaloneConfig<D>,
    control: &Control,
) -> Result<(), String> {
    let execution = execution::configure(&["node-loop"], cfg.worker_threads, false, true, true)?;
    let role_tag = cfg.role.as_str();
    let proc_name = cfg
        .proc_name
        .clone()
        .unwrap_or_else(|| format!("node-{role_tag}"));

    let loaded = load_model(&cfg)?;
    let (fabric, transport_peer_addr) = build_fabric(
        execution.transport(),
        &proc_name,
        cfg.transport_addr.as_deref(),
        cfg.enable_rdma,
        &cfg.rdma_nics,
        cfg.gpu_direct_rdma,
    )?;
    let layouts = Arc::new(Layouts::default());
    D::register_transfers(&layouts)?;

    let plans = cli_plans(&cfg, &loaded.checkpoint_dir, cfg.role)?;
    let engine_scope = execution.engine_scope()?;
    let (launched, native) = launch_fleet(control.speculation, plans, &fabric, &layouts)?;
    drop(engine_scope);
    let tiers::Tiers {
        host: host_pools,
        frontier: frontier_pools,
        storage: storage_pools,
    } = standalone_tiers(control, &cfg, launched.as_ref(), &fabric, &layouts, true)?;

    let mt_pool = execution.pool(cfg.role != NodeRole::Prefill)?;
    let stream_lane = mt_pool.lane("stream").unwrap();

    let listen = cfg
        .link_listen
        .clone()
        .unwrap_or_else(|| LinkAddr::from_str("tcp:127.0.0.1:0").unwrap());
    let link = Link::new_runtime(LinkConfig {
        name: proc_name.clone(),
        listen: Some(listen),
        ..LinkConfig::default()
    })
    .map_err(|e| format!("create node Link: {e}"))?;
    let advertised_link_addr = cfg
        .link_advertise
        .clone()
        .or_else(|| link.local_addr().map(|a| a.to_string()));
    let router_addr = dial_router(&link, &cfg.router_peer, &cfg.router_ep)?;
    let observations = control.observe(|| {
        let _affinity = execution.observation_scope().ok();
        observability::remote(&link, router_addr, Default::default())
    })?;
    let ctrl_ep_name = format!("node-{role_tag}");
    let node_ep = link
        .endpoint(&ctrl_ep_name, EndpointOpts::default())
        .map_err(|e| format!("create node control endpoint: {e}"))?;

    let rt = execution.runtime()?;
    let loop_handle = rt.loops().next().unwrap().clone();
    let link_source = link
        .runtime_source(|_, _| Flow::Idle)
        .map_err(|e| format!("link runtime_source: {e}"))?;
    let link_handle = attach_service(&loop_handle, link_source)?;

    let mut pp_handle = None;
    let mut pp_load_hook = None;
    let preprocess_info = if cfg.with_preprocess {
        let worker = WorkerPlan::cli(&cfg).build::<D>(
            &loaded.model,
            launched
                .as_ref()
                .and_then(|g| g.caches.preprocess_domain())
                .unwrap_or_else(|| D::initial_domain(&loaded.model, 0)),
            WorkerHost {
                link: &link,
                router: router_addr,
                advertised: advertised_link_addr.as_deref(),
                transport: Some((&fabric, &transport_peer_addr)),
                pool: &mt_pool,
            },
        )?;
        pp_handle = Some(attach_service(&loop_handle, worker.source)?);
        pp_load_hook = Some(worker.load);
        Some(worker.info)
    } else {
        None
    };

    let output_factory: Arc<dyn StreamOutputFactory> = D::output_factory(loaded.model.clone());
    let mut node = NodeMaster::new(
        NodeMasterConfig {
            control_ep: ctrl_ep_name,
            link_addr: advertised_link_addr.clone(),
            stream_config: default_stream_config(),
            tier_aware_stream: true,
            preprocess_info,
            preprocess_ep: cfg.preprocess_ep.clone(),
            max_outbound_pending_frames: cfg.max_outbound_pending_frames,
            max_outbound_pending_bytes: cfg.max_outbound_pending_bytes,
            ..NodeMasterConfig::new(router_addr, transport_peer_addr.clone())
        },
        link.clone(),
        node_ep,
        fabric,
        layouts,
        &mt_pool,
        stream_lane,
        output_factory,
        host_pools,
        launched.map(|g| g.specs).unwrap_or_default(),
    )
    .map_err(|e| format!("create NodeMaster: {e}"))?;
    node.add_request_group(native).map_err(|e| e.to_string())?;
    for frontier in frontier_pools {
        node.attach_frontier_pool(frontier)
            .map_err(|e| format!("attach host frontier pool: {e}"))?;
    }
    for (storage, spec, slots) in storage_pools {
        node.attach_storage_pool(storage)
            .map_err(|e| format!("attach L3 storage pool {}: {e}", spec.dir.display()))?;
        eprintln!(
            "{} [node]: attached L3 storage pool priority={} dir={} slots={} size_bytes={}",
            D::COMMAND,
            spec.priority,
            spec.dir.display(),
            slots,
            spec.size_bytes,
        );
    }
    if let Some(pp_load) = pp_load_hook {
        node.set_preprocess_load_provider(pp_load);
    }
    node.start_register_or_defer()
        .map_err(|e| format!("start_register_or_defer NodeMaster: {e}"))?;

    let ctrl = NodeControl::attach(&loop_handle, node)?;

    eprintln!(
        "{} [node]: proc={proc_name} role={role_tag} replicas={} tp={} model={} link={} transport={transport_peer_addr} router={}",
        D::COMMAND,
        cfg.replicas,
        cfg.tp,
        cfg.model_id,
        advertised_link_addr.as_deref().unwrap_or("-"),
        cfg.router_peer
    );
    control.bound(
        BoundEndpoints {
            link: link.local_addr(),
            ..Default::default()
        },
        ctrl.registration_probe(),
    );
    let termination = wait_for_shutdown(
        control,
        &[
            ("link", Some(&link_handle)),
            ("node", Some(ctrl.handle())),
            ("preprocess", pp_handle.as_ref()),
        ],
        &[],
    );
    eprintln!(
        "{} [node]: draining active requests and shutting down engines",
        D::COMMAND
    );

    control.drain_node(&ctrl, cfg.drain_timeout);
    drop(ctrl);
    if let Some(h) = pp_handle {
        h.detach();
    }
    drop(observations);
    link_handle.detach();
    link.close();
    rt.shutdown();
    execution.report(&rt);
    termination
}

/// Each local NodeMaster owns a separate Fabric. A device export crossing
/// this boundary needs a network peer even when both nodes share a process.
fn local_control<D: Deployment>(cfg: &StandaloneConfig<D>) -> Result<Option<&'static str>, String> {
    let network = cfg.enable_rdma || !cfg.rdma_nics.is_empty();
    if cfg.gpu_direct_rdma && (!network || cfg.kv_backing == KvBackingMode::Host) {
        return Err("all-in-one GPUDirect requires RDMA and CUDA KV backing".into());
    }
    Ok(network.then_some("127.0.0.1:0"))
}

fn check_split_kv(
    group: Option<&keel_node::ReplicaGroup>,
    layouts: &Layouts,
    direct: bool,
) -> Result<(), String> {
    if direct {
        return Ok(());
    }
    for spec in group.into_iter().flat_map(|group| &group.specs) {
        for &id in spec.replica.kv_pool().layout_regions() {
            let topology = layouts.topology(id).ok_or("missing all-in-one KV layout")?;
            if topology.ranks.iter().any(|place| {
                matches!(&place.region, keel_transport::RegionRef::Local(r)
                    if r.kind() == keel_transport::RegionKind::Device)
            }) {
                return Err(
                    "all-in-one split CUDA KV requires --enable-rdma and --gpu-direct-rdma".into(),
                );
            }
        }
    }
    Ok(())
}

pub(super) fn run_all_in_one<D: Deployment>(
    cfg: StandaloneConfig<D>,
    control: &Control,
) -> Result<(), String> {
    let execution = execution::configure(
        &["cluster-loop", "gateway-loop"],
        cfg.worker_threads,
        true,
        true,
        true,
    )?;
    let proc_name = cfg
        .proc_name
        .clone()
        .unwrap_or_else(|| format!("{}-all-in-one", D::NAMESPACE));
    let _observations = control.observe(|| {
        let _affinity = execution.observation_scope().ok();
        observability::console(&proc_name)
    })?;
    let loaded = load_model(&cfg)?;

    let listen = local_control(&cfg)?;
    let p_fabric_name = format!("{proc_name}-p");
    let d_fabric_name = format!("{proc_name}-d");
    let (p_fabric, p_transport_addr) = build_fabric(
        execution.transport(),
        &p_fabric_name,
        listen,
        cfg.enable_rdma,
        &cfg.rdma_nics,
        cfg.gpu_direct_rdma,
    )?;
    let p_layouts = Arc::new(Layouts::default());
    D::register_transfers(&p_layouts)?;
    let hybrid = cfg.role == NodeRole::Hybrid;
    let mode = if hybrid {
        NodeRole::Hybrid
    } else {
        NodeRole::Both
    };
    let mut p_plans = cli_plans(&cfg, &loaded.checkpoint_dir, mode)?;
    let d_plans = p_plans.split_off(cfg.replicas.max(1) as usize);
    let engine_scope = execution.engine_scope()?;
    let (p_launched, p_native) = launch_fleet(control.speculation, p_plans, &p_fabric, &p_layouts)?;
    drop(engine_scope);
    if !hybrid {
        check_split_kv(p_launched.as_ref(), &p_layouts, cfg.gpu_direct_rdma)?;
    }
    let tiers::Tiers {
        host: p_host_pools,
        frontier: p_frontier_pools,
        ..
    } = standalone_tiers(
        control,
        &cfg,
        p_launched.as_ref(),
        &p_fabric,
        &p_layouts,
        false,
    )?;

    let mt_pool = execution.pool(true)?;
    let stream_lane = mt_pool.lane("stream").unwrap();

    let link = Link::new_runtime(LinkConfig {
        name: proc_name.clone(),
        listen: cfg.link_listen.clone(),
        ..LinkConfig::default()
    })
    .map_err(|e| format!("create all-in-one Link: {e}"))?;
    let advertised_link_addr = cfg
        .link_advertise
        .clone()
        .or_else(|| link.local_addr().map(|a| a.to_string()));
    let router_ep = link
        .endpoint(&cfg.router_ep, EndpointOpts::default())
        .map_err(|e| format!("create router endpoint: {e}"))?;
    let router_addr = router_ep.addr();
    let p_ep = link
        .endpoint("node-p", EndpointOpts::default())
        .map_err(|e| format!("create prefill node endpoint: {e}"))?;
    let gw_ep = link
        .endpoint("gateway", EndpointOpts::default())
        .map_err(|e| format!("create gateway endpoint: {e}"))?;

    let (router_policy, router_cfg, prefill_assembly) = build_router_policy_and_config(&cfg);
    let mut router = assemble_router::<D>(
        Some(&cfg.model_id),
        &cfg.qos,
        router_policy,
        router_cfg,
        prefill_assembly,
    )?;
    router.set_require_compiled_constraints(cfg.constraint_pool.is_some());
    let router_svc = RouterEndpoint::new(router, link.clone(), router_ep);

    let worker = WorkerPlan {
        chunk_bytes: 0,
        ..WorkerPlan::cli(&cfg)
    }
    .build::<D>(
        &loaded.model,
        p_launched
            .as_ref()
            .and_then(|g| g.caches.preprocess_domain())
            .unwrap_or_else(|| D::initial_domain(&loaded.model, 0)),
        WorkerHost {
            link: &link,
            router: router_addr,
            advertised: advertised_link_addr.as_deref(),
            transport: Some((&p_fabric, &p_transport_addr)),
            pool: &mt_pool,
        },
    )?;
    let pp_src = worker.source;

    let output_factory: Arc<dyn StreamOutputFactory> = D::output_factory(loaded.model.clone());
    let mut node_p = NodeMaster::new(
        NodeMasterConfig {
            control_ep: "node-p".into(),
            link_addr: advertised_link_addr.clone(),
            heartbeat_interval: Duration::from_millis(200),
            stream_config: default_stream_config(),
            tier_aware_stream: true,
            preprocess_info: Some(worker.info),
            preprocess_ep: cfg.preprocess_ep.clone(),
            max_outbound_pending_frames: cfg.max_outbound_pending_frames,
            max_outbound_pending_bytes: cfg.max_outbound_pending_bytes,
            ..NodeMasterConfig::new(router_addr, p_transport_addr)
        },
        link.clone(),
        p_ep,
        p_fabric,
        p_layouts,
        &mt_pool,
        stream_lane.clone(),
        output_factory.clone(),
        p_host_pools,
        p_launched.map(|g| g.specs).unwrap_or_default(),
    )
    .map_err(|e| format!("create Prefill NodeMaster: {e}"))?;
    node_p
        .add_request_group(p_native)
        .map_err(|e| e.to_string())?;
    for frontier in p_frontier_pools {
        node_p
            .attach_frontier_pool(frontier)
            .map_err(|e| format!("attach prefill host frontier pool: {e}"))?;
    }
    node_p.set_preprocess_load_provider(worker.load);

    let mut node_d = if hybrid {
        None
    } else {
        let (d_fabric, d_transport_addr) = build_fabric(
            execution.transport(),
            &d_fabric_name,
            listen,
            cfg.enable_rdma,
            &cfg.rdma_nics,
            cfg.gpu_direct_rdma,
        )?;
        let d_layouts = Arc::new(Layouts::default());
        D::register_transfers(&d_layouts)?;
        let engine_scope = execution.engine_scope()?;
        let (d_launched, d_native) =
            launch_fleet(control.speculation, d_plans, &d_fabric, &d_layouts)?;
        drop(engine_scope);
        check_split_kv(d_launched.as_ref(), &d_layouts, cfg.gpu_direct_rdma)?;
        let tiers::Tiers {
            host: d_host_pools,
            frontier: d_frontier_pools,
            ..
        } = standalone_tiers(
            control,
            &cfg,
            d_launched.as_ref(),
            &d_fabric,
            &d_layouts,
            false,
        )?;

        let d_ep = link
            .endpoint("node-d", EndpointOpts::default())
            .map_err(|e| format!("create decode node endpoint: {e}"))?;
        let mut node = NodeMaster::new(
            NodeMasterConfig {
                control_ep: "node-d".into(),
                link_addr: advertised_link_addr.clone(),
                heartbeat_interval: Duration::from_millis(200),
                stream_config: default_stream_config(),
                tier_aware_stream: true,
                preprocess_ep: cfg.preprocess_ep.clone(),
                max_outbound_pending_frames: cfg.max_outbound_pending_frames,
                max_outbound_pending_bytes: cfg.max_outbound_pending_bytes,
                ..NodeMasterConfig::new(router_addr, d_transport_addr)
            },
            link.clone(),
            d_ep,
            d_fabric,
            d_layouts,
            &mt_pool,
            stream_lane,
            output_factory,
            d_host_pools,
            d_launched.map(|g| g.specs).unwrap_or_default(),
        )
        .map_err(|e| format!("create Decode NodeMaster: {e}"))?;
        node.add_request_group(d_native)
            .map_err(|e| e.to_string())?;
        for frontier in d_frontier_pools {
            node.attach_frontier_pool(frontier)
                .map_err(|e| format!("attach decode host frontier pool: {e}"))?;
        }
        Some(node)
    };

    node_p
        .start_register_or_defer()
        .map_err(|e| format!("start_register Prefill NodeMaster: {e}"))?;
    if let Some(node) = node_d.as_mut() {
        node.start_register_or_defer()
            .map_err(|e| format!("start_register Decode NodeMaster: {e}"))?;
    }

    let (mut mux, mux_source) = ResponseStreamMux::new(link.clone(), gw_ep);
    if let Some(ref addr) = advertised_link_addr {
        mux = mux.with_link_addr(addr.clone());
    }
    let router_bridge = RouterBridge::new(mux, router_addr, Duration::from_secs(30));
    let gw_handler = Arc::new(GenerationGatewayHandler::from_router(
        GenerationGatewayConfig::new(vec![cfg.model_id.clone()], TierId::new(cfg.tier.as_str())),
        Arc::new(ReqIdGenerator::new(cfg.gateway_id)),
        router_bridge,
    ));

    let ready = Arc::new(AtomicBool::new(false));
    let ready_check = ready.clone();
    let http_server = HttpServer::bind(HttpConfig {
        admission: cfg.admission.http.clone(),
        bind: cfg.bind,
        ..HttpConfig::default()
    })
    .map_err(|e| format!("bind HTTP server on {}: {e}", cfg.bind))?
    .with_sse_extension(D::sse_extension()?)
    .with_readiness_check(move || ready_check.load(Ordering::Acquire));
    let local_addr = http_server.local_addr();

    let rt = execution.runtime()?;
    let mut loops = rt.loops();
    let cluster_loop = loops.next().unwrap().clone();
    let gw_loop = loops.next().unwrap().clone();

    let link_source = link
        .runtime_source(|_, _| Flow::Idle)
        .map_err(|e| format!("link runtime_source: {e}"))?;
    let link_handle = attach_service(&cluster_loop, link_source)?;
    let router_loop = loops.next().unwrap_or_else(|| cluster_loop.clone());
    let (router_handle, usage_drain) = attach_router(&router_loop, router_svc, &cfg.qos)?;
    let pp_handle = attach_service(&cluster_loop, pp_src)?;

    let p_ctrl = NodeControl::attach(&cluster_loop, node_p)?;
    let d_ctrl = node_d
        .map(|node| NodeControl::attach(&cluster_loop, node))
        .transpose()?;

    let mux_handle = attach_service(&gw_loop, mux_source)?;
    let probe_handle = spawn_cluster_info_probe::<D>(
        &gw_loop,
        &gw_handler,
        cfg.model_id.clone(),
        TierId::new(cfg.tier.as_str()),
        false,
        ready.clone(),
        None,
    );

    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let (http_done_tx, http_done_rx) = std_mpsc::channel::<()>();
    let srv_handle = gw_loop.spawn_local(move || async move {
        let _ = http_server
            .serve(
                gw_handler,
                Box::pin(async move {
                    let _ = stop_rx.await;
                }),
            )
            .await;
        let _ = http_done_tx.send(());
    });

    let reg_deadline = Instant::now() + Duration::from_secs(15);
    while (!p_ctrl.is_registered() || d_ctrl.as_ref().is_some_and(|ctrl| !ctrl.is_registered()))
        && !control.shutdown.is_requested()
    {
        if Instant::now() >= reg_deadline {
            eprintln!(
                "{} [all-in-one]: warning: timed out waiting for node registration",
                D::COMMAND
            );
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }

    let backend = if cfg.mock {
        "mock"
    } else if cfg.dry_run {
        &format!("{}(dry-run)", D::BACKEND)
    } else {
        D::BACKEND
    };
    eprintln!(
        "{} [all-in-one]: listening on http://{local_addr} model={} backend={backend} replicas={} tp={} tier={}",
        D::COMMAND,
        cfg.model_id,
        cfg.replicas,
        cfg.tp,
        cfg.tier
    );

    let route = ready.clone();
    control.bound(
        BoundEndpoints {
            link: link.local_addr(),
            http: Some(local_addr),
            ..Default::default()
        },
        move || route.load(Ordering::Acquire),
    );
    let termination = wait_for_shutdown(
        control,
        &[
            ("link", Some(&link_handle)),
            ("router", Some(&router_handle)),
            ("preprocess", Some(&pp_handle)),
            ("prefill", Some(p_ctrl.handle())),
            ("decode", d_ctrl.as_ref().map(|ctrl| ctrl.handle())),
            ("mux", Some(&mux_handle)),
        ],
        &[Some(&srv_handle)],
    );
    eprintln!(
        "{} [all-in-one]: draining active requests and shutting down",
        D::COMMAND
    );

    // Ordered 4-phase shutdown:
    // 1. Stop accepting HTTP requests and wait for in-flight connections to finish.
    ready.store(false, Ordering::Release);
    let _ = stop_tx.send(());
    if http_done_rx
        .recv_timeout(control.remaining(cfg.drain_timeout + Duration::from_secs(2)))
        .is_err()
    {
        control.hooks.data.lock().outcome = Some(crate::hooks::Outcome::Interrupted);
    }
    drop(srv_handle);
    probe_handle.stop(Duration::from_secs(2));

    // 2. Drain Prefill first so any in-flight prefills complete KV handoff to Decode.
    control.drain_node(&p_ctrl, cfg.drain_timeout);
    // 3. Drain Decode once Prefill handoffs have completed.
    if let Some(ctrl) = &d_ctrl {
        control.drain_node(ctrl, cfg.drain_timeout);
    }
    // 4. Explicitly shut down engine child processes on both nodes before tearing down cluster.
    drop(p_ctrl);
    drop(d_ctrl);

    mux_handle.detach();
    pp_handle.detach();
    let termination = save_history(
        termination,
        &router_handle,
        usage_drain,
        control.remaining(cfg.drain_timeout),
    );
    router_handle.detach();
    link_handle.detach();
    link.close();
    rt.shutdown();
    execution.report(&rt);
    termination
}

pub(super) fn run_gateway_toml<D: Deployment>(
    cfg: GatewayConfig<D>,
    control: &Control,
) -> Result<(), String> {
    let bind: SocketAddr = cfg
        .gateway
        .bind
        .parse()
        .map_err(|e| format!("invalid gateway.bind '{}': {e}", cfg.gateway.bind))?;
    let link_listen = cfg
        .cluster
        .link_listen
        .as_deref()
        .map(|raw| {
            LinkAddr::from_str(raw).map_err(|e| format!("invalid cluster.link_listen '{raw}': {e}"))
        })
        .transpose()?;
    let cli = StandaloneConfig::<D> {
        backend: BackendOptions {
            model: cfg.model.backend,
            ..Default::default()
        },
        mode: ServeMode::Gateway,
        bind,
        proc_name: Some(cfg.cluster.proc_name),
        link_listen,
        link_advertise: cfg.cluster.link_advertise,
        router_peer: cfg.cluster.master,
        router_ep: cfg.cluster.router_ep,
        transport_addr: cfg.cluster.transport_addr,
        enable_rdma: cfg.cluster.enable_rdma,
        rdma_nics: cfg.cluster.rdma_nics,
        tier: cfg.gateway.default_tier,
        admission: cfg.gateway.admission,
        model_path: cfg.model.model_path,
        model_id: cfg.model.model_id,
        dry_run: cfg.model.dry_run,
        mock: cfg.model.mock,
        page_tokens: cfg.model.page_tokens,
        media_buffer_bytes: cfg.gateway.media_buffer_bytes.as_usize()?,
        media_fetch_timeout_ms: cfg.gateway.media_fetch_timeout_ms,
        media_url_text_fallback: cfg.gateway.media_url_text_fallback,
        media_max_images: cfg.gateway.media_max_images,
        media_max_bytes: cfg.gateway.media_max_bytes,
        stash_bytes: cfg.gateway.stash_bytes.as_u64(),
        chunk_cache_bytes: cfg.gateway.chunk_cache_bytes.as_u64(),
        chunk_fetch_timeout_ms: cfg.gateway.chunk_fetch_timeout_ms,
        chunk_cache: cfg.gateway.chunk_cache,
        constraint_pool: cfg.constraint_pool,
        with_preprocess: cfg.gateway.with_preprocess,
        fixed_preprocess: cfg.cluster.fixed_preprocess,
        preprocess_ep: cfg.gateway.preprocess_ep,
        gateway_id: cfg.gateway.gateway_id,
        worker_threads: cfg.cluster.worker_threads.max(1),
        drain_timeout: Duration::from_secs(cfg.cluster.drain_timeout_secs),
        ..StandaloneConfig::default()
    };
    run_gateway_with_affinity(
        cli,
        control,
        Some(&cfg.affinity),
        cfg.observability,
        cfg.gateway.trust_traceparent,
    )
}

fn standalone_tiers<D: Deployment>(
    control: &Control,
    cfg: &StandaloneConfig<D>,
    group: Option<&keel_node::ReplicaGroup>,
    fabric: &Fabric,
    layouts: &Layouts,
    include_storage: bool,
) -> Result<tiers::Tiers, String> {
    let storage: Vec<_> = cfg
        .storage_pools
        .iter()
        .filter(|_| include_storage)
        .map(|s| (s.clone(), StorageScope::Local))
        .collect();
    let tiers = tiers::build_tiers(
        group.map(|g| &g.caches),
        fabric,
        layouts,
        HostTierPlan {
            local: PersistentCapacity::from_limits(cfg.host_warm_slots, cfg.host_warm_bytes)?,
            pooled: PersistentCapacity::from_limits(cfg.host_cold_slots, cfg.host_cold_bytes)?,
            handoff_staging_slots: cfg.handoff_staging_slots,
            prefer_locked: true,
        },
        keel_node::FrontierBudgetConfig::new(
            cfg.host_local_frontier_bytes,
            cfg.host_pool_frontier_bytes,
        ),
        &storage,
        control.hooks.enabled().then_some(&control.hooks),
    )?;
    Ok(tiers.commit())
}

#[cfg(test)]
mod local_tests {
    use super::super::{cli::parse_all_in_one_subcmd, tests::Fixture};
    use super::*;

    #[test]
    fn split_fabric_requires_an_explicit_compatible_transport() {
        let parse = |args: &[&str]| {
            parse_all_in_one_subcmd::<Fixture>(args.iter().map(|arg| (*arg).to_string()).collect())
                .unwrap()
                .unwrap()
        };
        let host = parse(&["--mock"]);
        assert_eq!(local_control(&host).unwrap(), None);
        let direct = parse(&[
            "--rdma-nics",
            "rail-a,rail-b",
            "--gpu-direct-rdma",
            "--kv-backing",
            "cuda",
        ]);
        assert_eq!(direct.rdma_nics, ["rail-a", "rail-b"]);
        assert_eq!(local_control(&direct).unwrap(), Some("127.0.0.1:0"));
        let missing = parse(&["--gpu-direct-rdma"]);
        assert!(local_control(&missing).is_err());
        let mismatched = parse(&["--gpu-direct-rdma", "--enable-rdma", "--kv-backing", "host"]);
        assert!(local_control(&mismatched).is_err());
    }
}
