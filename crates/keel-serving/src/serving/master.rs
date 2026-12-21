use super::*;
struct EmbeddedGatewayState {
    ready: Arc<AtomicBool>,
    http_stop_tx: oneshot::Sender<()>,
    http_done_rx: std_mpsc::Receiver<()>,
    srv_handle: keel_runtime::JoinHandle<()>,
    probe_handle: keel_gateway::ClusterProbeHandle,
    mux_handle: SourceHandle,
    local_addr: SocketAddr,
}

pub(super) fn run_master<D: Deployment>(
    cfg: MasterConfig<D>,
    control: &Control,
) -> Result<(), String> {
    let with_preprocess = cfg.gateway.enabled && cfg.gateway.with_preprocess;
    let migration = handoff::Options::from_env()?;
    let passive = migration.as_ref().is_some_and(handoff::Options::passive);
    if migration.is_some() && (with_preprocess || !cfg.hooks.is_empty()) {
        return Err(
            "master handoff requires remote preprocessing and no untracked hook effects".into(),
        );
    }
    let workers = if cfg.gateway.enabled {
        cfg.gateway.effective_http_workers()
    } else {
        1
    };
    let http_names = (0..workers)
        .map(|i| {
            if workers == 1 {
                "master-http".to_owned()
            } else {
                format!("master-http-{i}")
            }
        })
        .collect::<Vec<_>>();
    let mut names = vec!["master-cluster"];
    names.extend(http_names.iter().map(String::as_str));
    names.push("master-admin");
    let execution = execution::configure_master::<D>(
        &cfg.affinity,
        &names,
        if with_preprocess {
            cfg.cluster.worker_threads.max(1)
        } else {
            0
        },
        with_preprocess,
    )?;
    let link_listen = LinkAddr::from_str(&cfg.cluster.link_listen).map_err(|e| {
        format!(
            "invalid cluster.link_listen '{}': {e}",
            cfg.cluster.link_listen
        )
    })?;
    let admin_bind: SocketAddr = cfg.cluster.admin_bind.parse().map_err(|e| {
        format!(
            "invalid cluster.admin_bind '{}': {e}",
            cfg.cluster.admin_bind
        )
    })?;
    let proc_name = if cfg.cluster.proc_name.is_empty() {
        "master".to_owned()
    } else {
        cfg.cluster.proc_name.clone()
    };

    let link = Link::new_runtime(LinkConfig {
        name: proc_name.clone(),
        listen: Some(link_listen.clone()),
        session_timeout: Duration::from_secs(cfg.cluster.link_session_timeout_secs.get().into()),
        ..LinkConfig::default()
    })
    .map_err(|e| format!("create master Link: {e}"))?;
    let bound_addr = link.local_addr().unwrap_or(link_listen);
    let advertised_link_addr = cfg
        .cluster
        .link_advertise
        .clone()
        .or_else(|| Some(bound_addr.to_string()));

    let router_ep = link
        .endpoint(&cfg.cluster.router_ep, EndpointOpts::default())
        .map_err(|e| format!("create router endpoint: {e}"))?;
    let router_addr = router_ep.addr();

    let mut router = live::Routing::prepare(&cfg)?.build(&cfg)?;
    let hooks = Arc::new(crate::hooks::HookManager::attach(
        &mut router,
        &cfg.hooks,
        |name| D::embedded_hook(&cfg, name),
    )?);
    let epoch = router.master_epoch();
    if let Some(opt) = &migration {
        opt.preflight(epoch)?;
    }
    let router_svc = RouterEndpoint::new(router, link.clone(), router_ep);

    let delivery = keel_gateway::DeliveryMetrics::for_tiers(
        cfg.router
            .qos
            .scheduling
            .groups
            .iter()
            .map(|g| g.tier.as_str()),
    );
    let observations = control.observe(|| {
        let _affinity = execution.observation_scope().ok();
        observability::master(&link, &cfg)
    })?;
    let control_server = |config: AdminHttpConfig| {
        AdminHttpServer::new(config, link.clone(), router_addr).map(|server| {
            let server = match observations.as_ref() {
                Some(recorder) => server.with_observability(recorder.history.clone()),
                None => server,
            };
            if cfg.gateway.enabled {
                server.with_delivery_metrics(delivery.clone())
            } else {
                server
            }
        })
    };
    let admin_server = control_server(AdminHttpConfig {
        bind: admin_bind,
        ..AdminHttpConfig::default()
    })
    .map_err(|e| format!("bind Admin HTTP server on {admin_bind}: {e}"))?;
    let admin_local_addr = admin_server.local_addr();
    let webui = if let Some(bind) = cfg.cluster.webui_bind {
        let server = control_server(AdminHttpConfig {
            bind,
            rpc_timeout: Duration::from_secs(4),
            ..AdminHttpConfig::default()
        })
        .map_err(|e| format!("bind read-only WebUI on {bind}: {e}"))?;
        Some(server.with_read_only_ui(keel_gateway::admin::ReadOnlyUi {
            html: include_str!("webui/index.html"),
            css: include_str!("webui/app.css"),
            js: include_str!("webui/app.js"),
        }))
    } else {
        None
    };

    let rt = execution.runtime()?;
    let mut loops = rt.loops();
    let cluster_loop = loops.next().unwrap().clone();
    let http_loops: Vec<_> = loops.by_ref().take(workers).collect();
    let admin_loop = loops.next().unwrap().clone();

    let link_source = link
        .runtime_source(|_, _| Flow::Idle)
        .map_err(|e| format!("link runtime_source: {e}"))?;
    let link_handle = attach_service(&cluster_loop, link_source)?;
    let dedicated = loops.next();
    if migration.is_some() && dedicated.is_none() {
        return Err("handoff requires a dedicated router loop".into());
    }
    let router_loop = dedicated.unwrap_or_else(|| cluster_loop.clone());
    let (router_handle, usage_drain, mut live) = live::attach(
        &router_loop,
        router_svc,
        passive,
        &cfg,
        delivery.clone(),
        hooks.clone(),
        control.hooks.clone(),
    )?;

    let mut _loaded_model: Option<LoadedModel<D>> = None;
    let mut pp_handle: Option<SourceHandle> = None;
    let mut pp_node_entry: Option<NodeControl> = None;
    let mut gateways = Vec::new();
    let mut ingress = Vec::new();

    if cfg.gateway.enabled {
        let gw_bind: SocketAddr = cfg
            .gateway
            .bind
            .parse()
            .map_err(|e| format!("invalid gateway.bind '{}': {e}", cfg.gateway.bind))?;
        let sse_extension = D::sse_extension()?;
        let http_servers = HttpServer::bind_workers(
            HttpConfig {
                trust_traceparent: cfg.gateway.trust_traceparent,
                admission: cfg.gateway.admission.http.clone(),
                bind: gw_bind,
                ..HttpConfig::default()
            },
            workers,
        )
        .map_err(|e| format!("bind embedded HTTP server on {gw_bind}: {e}"))?;

        let mut pp_handler_for_sync: Option<Arc<ModelPreprocessor<D::Model>>> = None;
        if cfg.gateway.with_preprocess {
            let loaded = load_model_params::<D>(
                cfg.model.model_path.as_deref(),
                &cfg.model.model_id,
                cfg.model.mock,
                &cfg.model.backend,
            )?;
            let mt_pool = execution.pool(false)?;
            let stream_lane = mt_pool.lane("stream").unwrap();
            let (fabric, transport_peer_addr) = build_fabric(
                execution.transport(),
                &proc_name,
                cfg.cluster.transport_addr.as_deref(),
                cfg.cluster.enable_rdma,
                &cfg.cluster.rdma_nics,
                false,
            )?;
            let mut worker = WorkerPlan::embedded(&cfg).build_controlled::<D>(
                &loaded.model,
                D::initial_domain(&loaded.model, cfg.model.page_tokens),
                WorkerHost {
                    link: &link,
                    router: router_addr,
                    advertised: advertised_link_addr.as_deref(),
                    transport: Some((&fabric, &transport_peer_addr)),
                    pool: &mt_pool,
                },
                Some(&live.admission),
            )?;
            let drain_control = worker.source.worker().drain_control();
            live.sync = worker.source.worker_mut().live_chunk_sync();
            live.set_worker(worker.handler.clone());
            pp_handler_for_sync = Some(worker.handler);
            pp_handle = Some(attach_service(&cluster_loop, worker.source)?);

            let layouts = Arc::new(Layouts::default());
            D::register_transfers(&layouts)?;
            let ctrl_ep = link
                .endpoint("master-preprocess-node", EndpointOpts::default())
                .map_err(|e| format!("create master preprocess node endpoint: {e}"))?;
            let output_factory: Arc<dyn StreamOutputFactory> =
                D::output_factory(loaded.model.clone());
            let mut node = NodeMaster::new(
                NodeMasterConfig {
                    control_ep: "master-preprocess-node".into(),
                    link_addr: advertised_link_addr.clone(),
                    stream_config: default_stream_config(),
                    tier_aware_stream: true,
                    preprocess_info: Some(worker.info),
                    preprocess_ep: cfg.gateway.preprocess_ep.clone(),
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
            .map_err(|e| format!("create master preprocess NodeMaster: {e}"))?;
            node.set_preprocess_load_provider(worker.load);
            node.set_preprocess_drain(drain_control);
            node.start_register_or_defer()
                .map_err(|e| format!("register master preprocess node: {e}"))?;
            pp_node_entry = Some(NodeControl::attach(&cluster_loop, node)?);
            _loaded_model = Some(loaded);
        }

        for (index, (http_loop, server)) in http_loops.into_iter().zip(http_servers).enumerate() {
            let endpoint_name = if index == 0 {
                "gateway".to_owned()
            } else {
                format!("gateway-{index}")
            };
            let gw_ep = link
                .endpoint(&endpoint_name, EndpointOpts::default())
                .map_err(|e| format!("create embedded gateway endpoint: {e}"))?;
            let (mut mux, mux_source) = ResponseStreamMux::new(link.clone(), gw_ep);
            if let Some(ref addr) = advertised_link_addr {
                mux = mux.with_link_addr(addr.clone());
            }
            let mut router_bridge = RouterBridge::new(mux, router_addr, Duration::from_secs(30))
                .with_live_timeouts(live.timeouts.clone());
            if let Some(ref addr) = advertised_link_addr {
                router_bridge = router_bridge.with_link_addr(addr.clone());
            }
            let gw_handler = Arc::new(
                GenerationGatewayHandler::from_router(
                    GenerationGatewayConfig::new(
                        vec![cfg.model.model_id.clone()],
                        TierId::new(cfg.gateway.default_tier.as_str()),
                    ),
                    Arc::new(ReqIdGenerator::new(cfg.gateway.gateway_id + index as u16)),
                    router_bridge,
                )
                .with_live_tier(live.tier.clone())
                .with_delivery_metrics(delivery.clone()),
            );
            if migration.is_some() {
                let gate = gw_handler.router_bridge().handoff();
                gate.enable_forwarding();
                if passive {
                    gate.standby()?;
                }
                live.gates.push(gate.clone());
                ingress.push(gate);
            }
            let ready = Arc::new(AtomicBool::new(false));
            let ready_check = ready.clone();
            let mut http_server = server
                .with_sse_extension(sse_extension.clone())
                .with_readiness_check(move || ready_check.load(Ordering::Acquire));
            live.http = Some(http_server.enable_runtime(&live.admission));
            live.ready.push(ready.clone());
            let gw_local_addr = http_server.local_addr();
            let pp_handler_for_sync = pp_handler_for_sync.clone();
            let mux_handle = attach_service(&http_loop, mux_source)?;
            let probe_handle = keel_gateway::RouteProbe {
                model: cfg.model.model_id.clone(),
                tier: live.tier.read().clone(),
                fixed_preprocess: false,
                ready: ready.clone(),
            }
            .spawn_with_tier(
                &http_loop,
                gw_handler.router_bridge().clone(),
                gw_handler.req_ids().clone(),
                Some(live.tier.clone()),
                move |domain| {
                    if let Some(handler) = &pp_handler_for_sync {
                        handler.set_domain(domain.clone());
                    }
                },
            );
            let (http_stop_tx, http_stop_rx) = oneshot::channel::<()>();
            let (http_done_tx, http_done_rx) = std_mpsc::channel::<()>();
            let srv_handle = http_loop.spawn_local(move || async move {
                let _ = http_server
                    .serve(
                        gw_handler,
                        Box::pin(async move {
                            let _ = http_stop_rx.await;
                        }),
                    )
                    .await;
                let _ = http_done_tx.send(());
            });
            gateways.push(EmbeddedGatewayState {
                ready,
                http_stop_tx,
                http_done_rx,
                srv_handle,
                probe_handle,
                mux_handle,
                local_addr: gw_local_addr,
            });
        }
    }

    let live = Arc::new(live);
    let controller = migration
        .map(|options| {
            handoff::start(
                options,
                cfg.clone(),
                live.clone(),
                link.clone(),
                epoch,
                advertised_link_addr
                    .clone()
                    .ok_or("missing advertised address")?,
                ingress,
                gateways.first().map(|gw| gw.local_addr),
                control.shutdown.clone(),
            )
        })
        .transpose()?;
    let admin_server = admin_server.with_runtime(live.clone());
    let mut control_handles = Vec::new();
    let mut control_stops = Vec::new();
    let webui_addr = webui.as_ref().map(|server| server.local_addr());
    if let Some(server) = &webui {
        eprintln!(
            "{} [master]: webui=http://{} (read-only)",
            D::COMMAND,
            server.local_addr()
        );
    }
    for server in std::iter::once(admin_server).chain(webui) {
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let (done_tx, done_rx) = std_mpsc::channel::<()>();
        control_handles.push(admin_loop.spawn_local(move || async move {
            let _ = server
                .serve(Box::pin(async move {
                    let _ = stop_rx.await;
                }))
                .await;
            let _ = done_tx.send(());
        }));
        control_stops.push((stop_tx, done_rx));
    }

    if let Some(gw) = gateways.first() {
        eprintln!(
            "{} [master]: proc={proc_name} link={bound_addr} admin=http://{admin_local_addr} gateway=http://{} model={}",
            D::COMMAND,
            gw.local_addr,
            cfg.model.model_id
        );
    } else {
        eprintln!(
            "{} [master]: proc={proc_name} link={bound_addr} admin=http://{admin_local_addr} gateway=disabled model={}",
            D::COMMAND,
            cfg.model.model_id
        );
    }

    let mut servers: Vec<_> = control_handles.iter().map(Some).collect();
    servers.extend(gateways.iter().map(|gw| Some(&gw.srv_handle)));
    let mut sources = vec![
        ("link", Some(&link_handle)),
        ("router", Some(&router_handle)),
        ("preprocess", pp_handle.as_ref()),
        ("node", pp_node_entry.as_ref().map(|n| n.handle())),
    ];
    sources.extend(gateways.iter().map(|gw| ("mux", Some(&gw.mux_handle))));
    keel_observability::Event::new("master", "service.listening").emit();
    let probes: Vec<_> = gateways.iter().map(|gw| gw.ready.clone()).collect();
    control.bound(
        BoundEndpoints {
            link: Some(bound_addr),
            admin: Some(admin_local_addr),
            http: gateways.first().map(|gw| gw.local_addr),
            webui: webui_addr,
        },
        move || probes.iter().all(|ready| ready.load(Ordering::Acquire)),
    );
    let mut termination = wait_for_shutdown(control, &sources, &servers);
    if let Some(task) = controller {
        control.shutdown.request();
        termination = termination.and(
            task.join()
                .map_err(|_| "handoff controller failed".to_owned())
                .and_then(|r| r),
        );
    }
    let usage_drain =
        usage_drain.filter(|_| live.phase.load(Ordering::Acquire) == handoff::SERVING);
    hooks.cancel();
    eprintln!("{} [master]: shutting down", D::COMMAND);

    keel_observability::Event::new("master", "service.draining").emit();
    let drain_timeout = live.drain_timeout();
    let deadline = Instant::now() + control.remaining(drain_timeout + Duration::from_secs(2));
    let mut drains = Vec::new();
    for gw in gateways {
        gw.ready.store(false, Ordering::Release);
        let _ = gw.http_stop_tx.send(());
        drains.push((
            gw.http_done_rx,
            gw.srv_handle,
            gw.probe_handle,
            gw.mux_handle,
        ));
    }
    for (done, server, probe, mux) in drains {
        if done
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .is_err()
        {
            control.hooks.data.lock().outcome = Some(crate::hooks::Outcome::Interrupted);
        }
        drop(server);
        probe.stop(deadline.saturating_duration_since(Instant::now()));
        mux.detach();
    }

    for (stop_tx, done_rx) in control_stops {
        let _ = stop_tx.send(());
        let _ = done_rx.recv_timeout(control.remaining(Duration::from_secs(5)));
    }
    drop(control_handles);

    if let Some(ctrl) = pp_node_entry {
        control.drain_node(&ctrl, drain_timeout);
        drop(ctrl);
    }
    if let Some(h) = pp_handle {
        h.detach();
    }
    let termination = save_history(
        termination,
        &router_handle,
        usage_drain,
        control.remaining(drain_timeout),
    );
    router_handle.detach();
    drop(observations);
    link_handle.detach();
    link.close();
    rt.shutdown();
    execution.report(&rt);
    termination
}
