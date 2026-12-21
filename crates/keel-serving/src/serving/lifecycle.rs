//! Host-owned startup, readiness and ordered shutdown.
//!
//! The supervisor owns all resources. Only bound address values, read-only
//! readiness probes and a per-instance stop request cross the thread boundary.
use super::*;
use crate::hooks::{LifecycleEvent::*, LocalHooks, Reason, ServiceRole};
use std::sync::{OnceLock, atomic::AtomicI32};

/// Where the process-wide Keel recorder is owned.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum Recording {
    /// Use whatever recorder the host installed. With no recorder, events are
    /// disabled. No collector, forwarder, export backend or guard is created.
    #[default]
    Host,
    /// Install the configured recorder and release it after draining this service.
    /// An active process-wide recorder prevents a second enabled installation.
    Service,
}

/// Listener addresses after resolving ephemeral ports. The Link address is
/// the local binding, independent of the advertised cluster address.
#[derive(Debug, Clone, Default)]
pub struct BoundEndpoints {
    pub link: Option<LinkAddr>,
    pub http: Option<SocketAddr>,
    pub admin: Option<SocketAddr>,
    pub webui: Option<SocketAddr>,
}

/// A cloneable, idempotent stop request for one service.
#[derive(Clone)]
pub struct ServingShutdown(Arc<AtomicBool>, Arc<AtomicI32>);

impl ServingShutdown {
    /// Starts the normal drain path. Use [`ServingHandle::join`] to await cleanup.
    pub fn request(&self) {
        self.request_signal(-1);
    }

    pub(super) fn request_signal(&self, signal: i32) {
        let _ = self
            .1
            .compare_exchange(0, signal, Ordering::AcqRel, Ordering::Acquire);
        self.0.store(true, Ordering::Release);
    }

    pub(super) fn reason(&self) -> Reason {
        match self.1.load(Ordering::Acquire) {
            libc::SIGTERM => Reason::Sigterm,
            libc::SIGINT => Reason::Sigint,
            _ => Reason::HostShutdown,
        }
    }

    pub fn is_requested(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

type Probe = Arc<dyn Fn() -> bool + Send + Sync>;
struct Binding {
    endpoints: BoundEndpoints,
    ready: Probe,
}

pub(super) struct Control {
    pub recording: Recording,
    pub speculation: Option<keel_engine::SpeculationOptions>,
    pub shutdown: ServingShutdown,
    started: std_mpsc::Sender<Binding>,
    pub hooks: Arc<LocalHooks>,
    probe: OnceLock<Probe>,
}

impl Control {
    pub fn observe<T>(
        &self,
        install: impl FnOnce() -> Result<T, String>,
    ) -> Result<Option<T>, String> {
        (self.recording == Recording::Service)
            .then(install)
            .transpose()
    }

    pub fn stop_flag(&self) -> Arc<AtomicBool> {
        self.shutdown.0.clone()
    }

    pub fn remaining(&self, configured: Duration) -> Duration {
        self.hooks.remaining(configured)
    }

    pub fn drain_node(&self, ctrl: &NodeControl, timeout: Duration) {
        if !ctrl.try_drain_and_wait(self.remaining(timeout)) {
            self.hooks.data.lock().outcome = Some(crate::hooks::Outcome::Interrupted);
        }
    }

    pub fn probe_ready(&self) {
        if self.hooks.enabled() && self.probe.get().is_some_and(|probe| probe()) {
            self.hooks.ready();
        }
    }
    pub fn bound(
        &self,
        endpoints: BoundEndpoints,
        ready: impl Fn() -> bool + Send + Sync + 'static,
    ) {
        let ready: Probe = Arc::new(ready);
        if self.hooks.enabled() {
            let _ = self.probe.set(ready.clone());
            let mut data = self.hooks.data.lock();
            if let Some(link) = &endpoints.link {
                data.endpoints.insert("link", link.to_string());
            }
            for (name, addr) in [
                ("http", endpoints.http),
                ("admin", endpoints.admin),
                ("webui", endpoints.webui),
            ] {
                if let Some(addr) = addr {
                    data.endpoints.insert(name, addr.to_string());
                }
            }
        }
        self.hooks.bound.store(true, Ordering::Release);
        self.hooks.notify(ServiceBound);
        self.probe_ready();
        if self.started.send(Binding { endpoints, ready }).is_err() {
            self.shutdown.request();
        }
    }
}

type Launch = Box<dyn FnOnce(&Control) -> Result<(), String> + Send>;

/// A typed, single-use serving configuration. Construction never installs a
/// signal handler or changes the host's exit status.
pub struct Serving {
    launch: Launch,
    hooks: Box<dyn FnOnce() -> Result<Arc<LocalHooks>, String> + Send>,
    node_name: Option<String>,
    recording: Recording,
    speculation: Option<keel_engine::SpeculationOptions>,
    shutdown: ServingShutdown,
}

impl Serving {
    fn new<D: Deployment>(
        role: ServiceRole,
        timeout: Duration,
        reserve: Duration,
        config: Result<Vec<crate::hooks::HookConfig>, String>,
        launch: impl FnOnce(&Control) -> Result<(), String> + Send + 'static,
    ) -> Self {
        let shutdown = ServingShutdown(Arc::default(), Arc::default());
        let flag = shutdown.0.clone();
        let hooks = Box::new(move || {
            LocalHooks::new(role, &config?, timeout, reserve, flag, |name| {
                D::lifecycle_hook(role, name)
            })
            .map(Arc::new)
        });
        Self {
            launch: Box::new(launch),
            recording: Recording::Host,
            speculation: None,
            shutdown,
            hooks,
            node_name: None,
        }
    }

    pub fn master<D: Deployment>(config: MasterConfig<D>) -> Self {
        Self::new::<D>(
            ServiceRole::Master,
            Duration::from_secs(config.cluster.drain_timeout_secs.min(30)),
            Duration::ZERO,
            config.validate().map(|_| config.hooks.clone()),
            move |control| run_master(config, control),
        )
    }

    pub fn node<D: Deployment>(config: NodeConfig<D>) -> Self {
        let mut config = config;
        if config.node.name.is_empty() {
            config.node.name = env::var("HOSTNAME")
                .ok()
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("node-{}", std::process::id()));
        }
        let name = config.node.name.clone();
        let mut serving = Self::new::<D>(
            ServiceRole::Node,
            config.node.lifecycle.timeout(),
            Duration::from_secs(config.node.lifecycle.shutdown_hook_reserve_secs),
            config.validate().map(|_| config.hooks.clone()),
            move |control| run_managed_node(config, control),
        );
        serving.node_name = Some(name);
        serving
    }

    pub fn gateway<D: Deployment>(config: GatewayConfig<D>) -> Self {
        Self::new::<D>(
            ServiceRole::Gateway,
            Duration::from_secs(config.cluster.drain_timeout_secs),
            Duration::ZERO,
            config.validate().map(|_| config.hooks.clone()),
            move |control| run_gateway_toml(config, control),
        )
    }

    pub fn standalone<D: Deployment>(config: StandaloneConfig<D>) -> Self {
        Self::new::<D>(
            config.hook_role(),
            config.drain_timeout,
            Duration::ZERO,
            config.validate().map(|_| config.hooks.clone()),
            move |control| match config.mode {
                ServeMode::AllInOne => run_all_in_one(config, control),
                ServeMode::Router => run_router(config, control),
                ServeMode::Gateway => run_gateway(config, control),
                ServeMode::Node => run_node(config, control),
            },
        )
    }

    /// Override the host policy on every managed replica and cold rebuild.
    /// Without an override the application's replica settings are preserved.
    pub fn speculation(mut self, options: keel_engine::SpeculationOptions) -> Self {
        self.speculation = Some(options);
        self
    }

    pub fn recording(mut self, recording: Recording) -> Self {
        self.recording = recording;
        self
    }

    /// May be acquired before startup. A stop request is observed at the next
    /// shutdown check, including after a synchronous backend launch completes.
    pub fn shutdown_handle(&self) -> ServingShutdown {
        self.shutdown.clone()
    }

    /// Block until local assembly finishes or fails. Cluster route availability
    /// is reported separately by [`ServingHandle::is_ready`].
    pub fn start(self) -> Result<ServingHandle, ServeError> {
        let (started, bound) = std_mpsc::channel();
        let hooks = (self.hooks)().map_err(ServeError::Runtime)?;
        hooks.data.lock().node_name = self.node_name;
        let control = Control {
            hooks: hooks.clone(),
            probe: OnceLock::new(),
            recording: self.recording,
            speculation: self.speculation,
            shutdown: self.shutdown.clone(),
            started,
        };
        let worker = thread::Builder::new()
            .name("keel-serving".into())
            .stack_size(8 << 20)
            .spawn(move || {
                let result = control
                    .hooks
                    .emit(ServiceStarting)
                    .and_then(|_| (self.launch)(&control));
                let reason = if result.is_err() {
                    if control.hooks.bound.load(Ordering::Acquire) {
                        Reason::RuntimeFailure
                    } else {
                        Reason::StartupFailure
                    }
                } else {
                    control.shutdown.reason()
                };
                control.hooks.finish(reason, result.is_err());
                result
            })
            .map_err(|e| ServeError::Runtime(format!("spawn supervisor: {e}")))?;
        match bound.recv() {
            Ok(binding) => Ok(ServingHandle {
                binding,
                hooks,
                shutdown: self.shutdown,
                worker: Some(worker),
            }),
            Err(_) => {
                join(worker)?;
                Err(ServeError::Runtime("service stopped during startup".into()))
            }
        }
    }
}

type Supervisor = thread::JoinHandle<Result<(), String>>;

fn join(worker: Supervisor) -> Result<(), ServeError> {
    worker
        .join()
        .map_err(|_| ServeError::Runtime("service supervisor panicked".into()))?
        .map_err(ServeError::Runtime)
}

/// Running service. Dropping the handle requests shutdown without blocking.
/// Use [`Self::shutdown`] to reclaim listeners and workers before continuing.
#[must_use = "dropping the service handle requests shutdown"]
pub struct ServingHandle {
    binding: Binding,
    hooks: Arc<LocalHooks>,
    shutdown: ServingShutdown,
    worker: Option<Supervisor>,
}

impl ServingHandle {
    /// Local lifecycle counters without command lines, event payloads or environment.
    pub fn hook_status(&self) -> Vec<serde_json::Value> {
        self.hooks.status()
    }
    pub fn endpoints(&self) -> &BoundEndpoints {
        &self.binding.endpoints
    }

    /// Gateway readiness follows the live route probe on every HTTP worker.
    /// A node reports registration, including standby for a managed agent.
    pub fn is_ready(&self) -> bool {
        !self.shutdown.is_requested() && !self.is_finished() && (self.binding.ready)()
    }

    pub fn is_finished(&self) -> bool {
        self.worker
            .as_ref()
            .is_none_or(thread::JoinHandle::is_finished)
    }

    /// A timeout leaves the service running. Call [`Self::join`] after an
    /// unexpected exit to retrieve the error.
    pub fn wait_ready(&self, timeout: Duration) -> bool {
        let start = Instant::now();
        while !self.shutdown.is_requested() && !self.is_finished() {
            if self.is_ready() {
                return true;
            }
            let remaining = timeout.saturating_sub(start.elapsed());
            if remaining.is_zero() {
                return false;
            }
            thread::sleep(remaining.min(Duration::from_millis(10)));
        }
        false
    }

    pub fn shutdown_handle(&self) -> ServingShutdown {
        self.shutdown.clone()
    }

    /// Request an ordered drain and block until all role cleanup has returned.
    pub fn shutdown(self) -> Result<(), ServeError> {
        self.shutdown.request();
        self.join()
    }

    /// Block until a stop request, remote shutdown or service error.
    pub fn join(mut self) -> Result<(), ServeError> {
        join(self.worker.take().expect("service handle owns one worker"))
    }
}

impl Drop for ServingHandle {
    fn drop(&mut self) {
        self.shutdown.request();
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::Fixture;
    use super::*;

    #[test]
    fn provisional_replicas_follow_discovered_locality() {
        assert!(Fixture::provisional_replicas(&[]).is_empty());
        let groups = Fixture::provisional_replicas(&[Some(1), Some(1), Some(0), None, None]);
        assert_eq!(groups.iter().map(|r| r.tp).collect::<Vec<_>>(), [2, 1, 2]);
        assert_eq!(groups[0].gpu_numa_nodes, [Some(1), Some(1)]);
        assert_eq!(groups[1].name, "r1");
        assert_eq!(groups[2].gpu_numa_nodes, [None, None]);
    }

    #[test]
    fn routers_release_bound_listeners_and_stop_independently() {
        let router = |link_listen: LinkAddr| {
            Serving::standalone(StandaloneConfig::<Fixture> {
                mode: ServeMode::Router,
                link_listen: Some(link_listen),
                ..Default::default()
            })
        };
        let listen = LinkAddr::Tcp("127.0.0.1:0".parse().unwrap());
        let first = router(listen.clone()).start().unwrap();
        let second = router(listen).start().unwrap();
        let address = first.endpoints().link.clone().unwrap();
        assert_ne!(Some(&address), second.endpoints().link.as_ref());
        assert!(router(address.clone()).start().is_err());
        assert!(first.is_ready());
        first.shutdown_handle().request();
        assert!(!first.is_ready());
        first.join().unwrap();
        let replacement = router(address).start().unwrap();
        assert!(second.is_ready());
        replacement.shutdown().unwrap();
        second.shutdown().unwrap();
    }

    #[test]
    fn master_returns_bind_failure_and_releases_partial_assembly() {
        let occupied = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let mut cfg = MasterConfig::<Fixture>::default();
        cfg.affinity.mode = keel_runtime::affinity::AffinityMode::Off;
        cfg.cluster.link_listen = "tcp:127.0.0.1:0".into();
        cfg.cluster.admin_bind = "127.0.0.1:0".into();
        cfg.cluster.webui_bind = Some(occupied.local_addr().unwrap());
        cfg.gateway.enabled = false;
        let failure = Serving::master(cfg.clone()).start().err().unwrap();
        assert!(
            failure.to_string().contains("bind read-only WebUI"),
            "{failure}"
        );
        drop(occupied);
        let handle = Serving::master(cfg).start().unwrap();
        assert!(handle.is_ready());
        assert!(handle.endpoints().http.is_none());
        let admin = handle.endpoints().admin.unwrap();
        let webui = handle.endpoints().webui.unwrap();
        handle.shutdown().unwrap();
        std::net::TcpListener::bind(admin).unwrap();
        std::net::TcpListener::bind(webui).unwrap();
    }

    #[test]
    fn invalid_gateway_settings_fail_before_binding() {
        let mut config = StandaloneConfig::<Fixture> {
            mode: ServeMode::Gateway,
            with_preprocess: false,
            fixed_preprocess: true,
            ..Default::default()
        };
        assert!(config.validate().unwrap_err().contains("fixed_preprocess"));
        config.with_preprocess = true;
        config.validate().unwrap();
        config.drain_timeout = Duration::MAX;
        assert!(config.validate().is_err());
        config.drain_timeout = Duration::ZERO;
        config.prefill.cost_exponent = f64::NAN;
        assert!(config.validate().is_err());
        let config = "[cluster]\nfixed_preprocess=true\n[gateway]\nwith_preprocess=false\n";
        assert!(
            GatewayConfig::<Fixture>::from_toml_str(config)
                .err()
                .unwrap()
                .contains("fixed_preprocess")
        );
    }

    #[test]
    fn embedded_gateway_reports_live_route_and_releases_socket() {
        let config = StandaloneConfig::<Fixture> {
            model_path: Some(PathBuf::from(".")),
            bind: "127.0.0.1:0".parse().unwrap(),
            mock: true,
            worker_threads: 2,
            ..Default::default()
        };
        let service = Serving::standalone(config);
        let shutdown = service.shutdown_handle();
        let handle = service.start().unwrap();
        let addr = handle.endpoints().http.unwrap();
        assert!(handle.wait_ready(Duration::from_secs(10)));
        shutdown.request();
        handle.join().unwrap();
        std::net::TcpListener::bind(addr).unwrap();
    }
}
