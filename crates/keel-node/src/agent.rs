//! Model-agnostic managed node daemon (`NodeAgent`) and [`WorkloadFactory`] trait.
//!
//! Binds the node's `control_ep` once for the entire process lifetime and drives the
//! `NODE_HELLO` -> standby -> `ASSIGN_NODE_SPEC` -> active `NodeMaster` -> `STOP_WORKLOAD` /
//! `WORKLOAD_STOPPED` / `FENCE_NODE` / `SHUTDOWN_NODE` lifecycle without ever unbinding
//! `control_ep`.

mod session;
mod workload;

use std::any::Any;
use std::collections::BTreeMap;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use keel_engine::Layouts;
use keel_link::{
    Addr, CallOpts, Endpoint, EndpointOpts, Flush, Incoming, Link, PeerEvent, Prio, SendOpts, Watch,
};
use keel_multithread::{Lane, Pool};
use keel_router::wire::{
    ASSIGN_NODE_SPEC, FENCE_NODE, NODE_ADMISSION_REJECTED, NODE_HELLO, NodeHelloReply,
    NodeHelloReq, SHUTDOWN_NODE, STOP_WORKLOAD, WORKLOAD_STOPPED, WorkloadStoppedMsg,
};
use keel_router::{
    HardwareInventory, IncarnationId, NodeAssignment, NodeId, wire::PreprocessWorkerInfo,
};
use keel_runtime::sync::oneshot;
use keel_runtime::{Cx, Flow, LoopConfig, LoopId, Registrar, Runtime, Source};
use keel_stream::StreamConfig;
use keel_transport::Fabric;

use crate::StreamOutputFactory;
use crate::config::{
    HostPoolAttachment, ManagedReplicaSpec, NodeMasterConfig, StoragePoolAttachment,
};
use crate::master::{NodeError, NodeLifecycleSignal, NodeMaster};
use crate::runtime::NodeMasterSource;

const SHUTDOWN_POLL_INTERVAL: Duration = Duration::from_millis(25);
const STANDBY_WAIT_SLICE: Duration = Duration::from_millis(10);

/// Per-assignment settings that are known only when a workload is built.
#[derive(Default)]
pub struct WorkloadOptions {
    /// Rank processes share the assignment lifetime without advertising additional capacity.
    pub members: Vec<keel_engine_protocol::client::MemberProcess>,
    /// Validate and apply the model-owned preprocessing part of a runtime revision.
    pub preprocess_tuning: Option<crate::master::PreprocessTuning>,
    /// Set the preprocessing and media gates, then report whether both are idle.
    pub preprocess_drain: Option<Box<dyn Fn(bool, bool) -> bool + Send>>,
    pub preprocess_load: Option<Box<dyn Fn() -> keel_router::wire::PreprocessLoadReport + Send>>,
    /// Pause chunk reporting at seal, or resume on the selected controller.
    pub chunk_migration: Option<Box<dyn Fn(Option<Addr>) -> Result<(), String> + Send>>,
    pub max_outbound_pending_frames: Option<usize>,
    pub max_outbound_pending_bytes: Option<usize>,
}

/// Materialized local workload returned by [`WorkloadFactory::build_workload`] for one
/// `NodeAssignment` generation.
pub struct BuiltNodeWorkload {
    pub options: WorkloadOptions,
    pub replicas: Vec<ManagedReplicaSpec>,
    pub request_replicas: Vec<crate::RequestReplicaSpec>,
    pub host_pools: Vec<HostPoolAttachment>,
    pub frontier_pools: Vec<crate::FrontierPoolAttachment>,
    pub storage_pools: Vec<StoragePoolAttachment>,
    pub preprocess_info: Option<PreprocessWorkerInfo>,
    pub output_factory: Arc<dyn StreamOutputFactory>,
    /// Optional RAII guard (e.g. per-assignment PreprocessWorker/ChunkReporter stop handle)
    /// dropped automatically when the workload stops or is fenced.
    pub guard: Option<Box<dyn Any + Send>>,
}

/// Read-only runtime context passed to [`WorkloadFactory::build_workload`].
pub struct WorkloadContext<'a> {
    pub node_id: NodeId,
    pub incarnation: IncarnationId,
    /// Current control endpoint when building this assignment. A running
    /// workload switches its chunk reporter through WorkloadOptions.
    pub router_addr: Addr,
    pub link: &'a Link,
    pub fabric: &'a Arc<Fabric>,
    pub layouts: &'a Arc<Layouts>,
    pub pool: &'a Pool,
}

/// Managed session transitions. Only Ready, Draining, Resumed and Drained run on the
/// reactor. Observers must enqueue those notifications without waiting.
#[derive(Clone, Copy, Debug)]
pub enum AgentEvent {
    Connected(NodeId, IncarnationId),
    Registered,
    Disconnected,
    Rejoining,
    Fenced,
    Standby,
    Built,
    Ready,
    Draining,
    Drained,
    Resumed,
    ExitPending,
    Reassigning,
    SessionLost,
    Stopping { forced: bool, quarantined: bool },
    Failed,
    Stopped,
    Shutdown { timed_out: bool },
    Expired,
}

/// Optional local lifecycle port. A failed preflight follows the ordinary
/// assignment build failure path without exposing any workload.
pub trait AgentObserver: Send + Sync {
    fn starting(&self, generation: u64, cancel: &AtomicBool) -> Result<(), String>;
    fn event(&self, event: AgentEvent);
    /// A rate-limited snapshot, sampled without waiting on the control path.
    fn summary(&self) -> Option<Vec<keel_router::wire::HookSummary>> {
        None
    }
}

pub(crate) fn report_hooks(
    observer: &dyn AgentObserver,
    endpoint: &Endpoint,
    router: Addr,
    node_id: NodeId,
    incarnation: IncarnationId,
    generation: u64,
) {
    if let Some(hooks) = observer.summary() {
        let _ = endpoint.send(
            router,
            &keel_router::wire::NODE_HOOK_REPORT,
            keel_router::wire::NodeHookReport {
                node_id,
                incarnation,
                generation,
                hooks,
            },
            SendOpts::default(),
        );
    }
}

/// Model-supplied factory materializing replicas, KV pools, and optional preprocessing
/// workers from a router-pushed [`NodeAssignment`].
pub trait WorkloadFactory: Send + Sync {
    fn build_workload(
        &self,
        assignment: &NodeAssignment,
        ctx: &WorkloadContext<'_>,
    ) -> Result<BuiltNodeWorkload, String>;
}

/// A disconnected instance always retires its workload. This policy only
/// controls whether the agent requests a new identity and assignment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DisconnectPolicy {
    Exit,
    #[default]
    Rejoin,
    AwaitController,
}

/// Configuration for a managed [`NodeAgent`] daemon.
#[derive(Debug, Clone)]
pub struct NodeAgentConfig {
    pub node_name: String,
    pub router_addr: Addr,
    pub control_ep: String,
    pub link_addr: Option<String>,
    pub transport_peer_addr: String,
    pub inventory: HardwareInventory,
    pub labels: BTreeMap<String, String>,
    pub role_hint: Option<String>,
    pub heartbeat_interval: Duration,
    pub stream_config: StreamConfig,
    pub tier_aware_stream: bool,
    pub tier_stream_configs: BTreeMap<String, StreamConfig>,
    pub preprocess_ep: String,
    pub rpc_timeout: Duration,
    pub max_outbound_pending_frames: usize,
    pub max_outbound_pending_bytes: usize,
    pub hello_retry_backoff: Duration,
    pub on_disconnect: DisconnectPolicy,
    /// End the agent after reporting a permanently fenced workload. Only
    /// enable when a supervisor can replace the entire worker process.
    pub exit_on_kv_loss: bool,
    /// Time for a local termination signal to complete master-directed
    /// evacuation, including workload acknowledgement. Zero exits immediately.
    pub shutdown_timeout: Duration,
}

impl NodeAgentConfig {
    pub fn new(
        node_name: impl Into<String>,
        router_addr: Addr,
        transport_peer_addr: impl Into<String>,
    ) -> Self {
        Self {
            node_name: node_name.into(),
            router_addr,
            control_ep: "node".into(),
            link_addr: None,
            transport_peer_addr: transport_peer_addr.into(),
            inventory: HardwareInventory::default(),
            labels: BTreeMap::new(),
            role_hint: None,
            heartbeat_interval: Duration::from_secs(1),
            stream_config: StreamConfig::default(),
            tier_aware_stream: false,
            tier_stream_configs: BTreeMap::new(),
            preprocess_ep: "preprocess".into(),
            rpc_timeout: Duration::from_secs(30),
            max_outbound_pending_frames: 256,
            max_outbound_pending_bytes: 16 << 20,
            hello_retry_backoff: Duration::from_millis(200),
            on_disconnect: DisconnectPolicy::Rejoin,
            exit_on_kv_loss: false,
            shutdown_timeout: Duration::from_secs(300),
        }
    }
}

pub(crate) type RegistrationProbe =
    Arc<parking_lot::Mutex<Option<Box<dyn Fn() -> bool + Send + Sync>>>>;

type OpenTransport = dyn Fn() -> Result<(Arc<Fabric>, Arc<Layouts>), String> + Send + Sync;

struct WorkloadTransport {
    // Drop unpublished topology references while registration backends still exist.
    layouts: Arc<Layouts>,
    fabric: Arc<Fabric>,
}

/// Managed node daemon orchestrating `NODE_HELLO`, standby control message handling,
/// dynamic workload materialization via [`WorkloadFactory`], and active [`NodeMaster`] hosting.
pub struct NodeAgent {
    observer: Option<Arc<dyn AgentObserver>>,
    stop_deadline: Arc<OnceLock<Instant>>,
    config: NodeAgentConfig,
    link: Link,
    transport: Option<WorkloadTransport>,
    reopen_transport: Option<Box<OpenTransport>>,
    pool: Pool,
    stream_lane: Lane,
    factory: Arc<dyn WorkloadFactory>,
    endpoint: Option<Endpoint>,
    session: Option<(keel_link::SessionId, keel_link::Incarnation)>,
    registered: RegistrationProbe,
    handoff: crate::handoff::Handoff,
    link_driven_externally: bool,
    dedicated_transport: bool,
    link_loop: LoopConfig,
    agent_loop: LoopConfig,
}

enum HelloOutcome {
    Connected(Box<NodeHelloReply>),
    Retired,
    Rejected,
    Shutdown,
}

enum ActiveRunOutcome {
    TransportLost,
    StartupShutdown { timed_out: bool },
    Fenced,
    Shutdown,
    Rehandshake,
    StopWorkload,
    MemberExited,
    Reassign(Box<NodeAssignment>),
}

impl NodeAgent {
    /// Creates a new [`NodeAgent`] and binds `config.control_ep` once on `link`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: NodeAgentConfig,
        link: Link,
        fabric: Arc<Fabric>,
        layouts: Arc<Layouts>,
        pool: Pool,
        stream_lane: Lane,
        factory: Arc<dyn WorkloadFactory>,
    ) -> Result<Self, NodeError> {
        let endpoint = link.endpoint(&config.control_ep, EndpointOpts::default())?;
        Ok(Self::with_endpoint(
            config,
            link,
            endpoint,
            fabric,
            layouts,
            pool,
            stream_lane,
            factory,
        ))
    }

    /// Creates a new [`NodeAgent`] taking ownership of an already-bound control [`Endpoint`].
    #[allow(clippy::too_many_arguments)]
    pub fn with_endpoint(
        config: NodeAgentConfig,
        link: Link,
        endpoint: Endpoint,
        fabric: Arc<Fabric>,
        layouts: Arc<Layouts>,
        pool: Pool,
        stream_lane: Lane,
        factory: Arc<dyn WorkloadFactory>,
    ) -> Self {
        endpoint.watch(Watch::All);
        Self {
            config,
            link,
            observer: None,
            stop_deadline: Arc::default(),
            transport: Some(WorkloadTransport { layouts, fabric }),
            reopen_transport: None,
            pool,
            stream_lane,
            factory,
            endpoint: Some(endpoint),
            session: None,
            registered: Arc::default(),
            handoff: Default::default(),
            link_driven_externally: false,
            dedicated_transport: false,
            link_loop: LoopConfig::thread("keel-node-link"),
            agent_loop: LoopConfig::current("keel-node-agent"),
        }
    }

    pub fn with_observer(mut self, observer: Arc<dyn AgentObserver>) -> Self {
        self.observer = Some(observer);
        self
    }

    /// Publish each activated successor to process-wide services. The callback
    /// runs on the control owner and must return without waiting for network I/O.
    pub fn with_router_change(mut self, update: impl Fn(Addr) + Send + Sync + 'static) -> Self {
        self.handoff.router_change = Some(Box::new(update));
        self
    }

    /// Let an outer supervisor charge pre-drain work to the same absolute deadline.
    pub fn with_shutdown_deadline(mut self, deadline: Arc<OnceLock<Instant>>) -> Self {
        self.stop_deadline = deadline;
        self
    }

    fn observe(&self, event: AgentEvent) {
        if let Some(observer) = &self.observer {
            observer.event(event);
        }
    }

    /// Select this only when the agent owns all peer traffic on its Fabric.
    pub fn with_dedicated_transport(mut self) -> Self {
        self.dedicated_transport = true;
        self
    }

    /// Give each assignment its own transport backend and layout registry.
    /// The first assignment uses the resources passed at construction. After
    /// teardown, `open` must rebind the advertised address and install the
    /// deployment's planners before another assignment can publish regions.
    /// The factory must not retain the resources across assignments.
    pub fn with_assignment_transport(
        mut self,
        open: impl Fn() -> Result<(Arc<Fabric>, Arc<Layouts>), String> + Send + Sync + 'static,
    ) -> Self {
        self.reopen_transport = Some(Box::new(open));
        self.with_dedicated_transport()
    }

    fn build_assignment(
        &mut self,
        node_id: NodeId,
        incarnation: IncarnationId,
        assignment: &NodeAssignment,
        termination: &Termination,
        interrupted: &mut Option<ActiveRunOutcome>,
    ) -> Result<BuiltNodeWorkload, String> {
        if self.transport.is_none() {
            let open = self
                .reopen_transport
                .as_ref()
                .expect("assignment transport factory");
            let (fabric, layouts) = open()?;
            self.transport = Some(WorkloadTransport { layouts, fabric });
        }
        let transport = self.transport.as_ref().expect("assignment transport");
        let ctx = WorkloadContext {
            node_id,
            incarnation,
            router_addr: self.config.router_addr,
            link: &self.link,
            fabric: &transport.fabric,
            layouts: &transport.layouts,
            pool: &self.pool,
        };
        let build = |cancel: &AtomicBool| {
            if let Some(observer) = &self.observer {
                observer.starting(assignment.generation, cancel)?;
            }
            if termination.requested() || cancel.load(Ordering::Acquire) {
                return Err("shutdown during workload startup".into());
            }
            self.factory.build_workload(assignment, &ctx)
        };
        // The constructing thread also owns the children after publication.
        // Only the control mailbox is lent to the short-lived watcher.
        let cancel = Arc::new(AtomicBool::new(false));
        let expected = self.session;
        let router = self.config.router_addr;
        let connected = self.link.session_probe(router.peer, expected);
        let endpoint = self.endpoint.as_mut().expect("startup agent endpoint");
        std::thread::scope(|scope| {
            let (done, rx) = std::sync::mpsc::channel::<()>();
            let abort = cancel.clone();
            let watcher = std::thread::Builder::new()
                .name("keel-member-start".into())
                .spawn_scoped(scope, move || {
                    while matches!(rx.try_recv(), Err(std::sync::mpsc::TryRecvError::Empty)) {
                        let outcome = if termination.requested() {
                            ActiveRunOutcome::StopWorkload
                        } else if !connected() {
                            ActiveRunOutcome::Rehandshake
                        } else {
                            let Some(Incoming::Message(env)) =
                                endpoint.poll_timeout(Some(SHUTDOWN_POLL_INTERVAL))
                            else {
                                continue;
                            };
                            if env.from() != router || env.source_session() != expected {
                                continue;
                            }
                            let method = env.method();
                            if method == ASSIGN_NODE_SPEC.id() {
                                let Ok(cmd) = env.take(&ASSIGN_NODE_SPEC) else {
                                    continue;
                                };
                                if cmd.node_id != node_id
                                    || cmd.incarnation != incarnation
                                    || cmd.assignment.generation <= assignment.generation
                                {
                                    continue;
                                }
                                ActiveRunOutcome::Reassign(Box::new(cmd.assignment))
                            } else if method == FENCE_NODE.id() {
                                let Ok(msg) = env.take(&FENCE_NODE) else {
                                    continue;
                                };
                                if msg.node_id != node_id || msg.incarnation != incarnation {
                                    continue;
                                }
                                ActiveRunOutcome::Fenced
                            } else if method == STOP_WORKLOAD.id() {
                                let Ok(msg) = env.take(&STOP_WORKLOAD) else {
                                    continue;
                                };
                                if msg.node_id != node_id
                                    || msg.incarnation != incarnation
                                    || msg.generation != assignment.generation
                                {
                                    continue;
                                }
                                ActiveRunOutcome::StopWorkload
                            } else if method == SHUTDOWN_NODE.id() {
                                let Ok(msg) = env.take(&SHUTDOWN_NODE) else {
                                    continue;
                                };
                                if msg.node_id != node_id
                                    || msg.incarnation != incarnation
                                    || msg.generation != assignment.generation
                                {
                                    continue;
                                }
                                ActiveRunOutcome::StartupShutdown {
                                    timed_out: msg.reason
                                        == keel_router::wire::ShutdownNodeMsg::STOP_TIMEOUT,
                                }
                            } else {
                                continue;
                            }
                        };
                        abort.store(true, Ordering::Release);
                        return Some(outcome);
                    }
                    None
                })
                .map_err(|e| e.to_string())?;
            let result = keel_engine_protocol::client::with_startup_cancel(cancel.clone(), || {
                build(&cancel)
            });
            drop(done);
            *interrupted = watcher.join().map_err(|_| "startup watcher panicked")?;
            result
        })
    }

    fn retire_transport(&mut self) {
        if self.dedicated_transport
            && let Some(transport) = &self.transport
        {
            transport.fabric.disconnect_peers();
        }
        if self.reopen_transport.is_some() {
            // Dropping the last Fabric drains local I/O, closes listeners and
            // releases per-rail registrations before standby or rejoin.
            drop(self.transport.take());
        }
    }

    /// Configure the dedicated link thread and the caller-driven workload loop.
    pub fn with_loop_configs(mut self, link: LoopConfig, agent: LoopConfig) -> Self {
        self.link_loop = link;
        self.agent_loop = agent;
        self
    }

    pub fn config(&self) -> &NodeAgentConfig {
        &self.config
    }

    pub fn link(&self) -> &Link {
        &self.link
    }

    pub fn endpoint(&self) -> &Endpoint {
        self.endpoint.as_ref().expect("agent endpoint present")
    }

    /// Tracks a live registration, including standby between assignments.
    pub fn registration_probe(&self) -> impl Fn() -> bool + Send + Sync + 'static + use<> {
        let registered = self.registered.clone();
        move || registered.lock().as_ref().is_some_and(|probe| probe())
    }

    /// Runs the managed node daemon until `shutdown` is set or `SHUTDOWN_NODE` is received.
    pub fn run(self, shutdown: Arc<AtomicBool>) -> Result<(), NodeError> {
        self.run_with_startup(shutdown, || {})
    }

    /// Publish startup only after the control link driver has attached.
    /// Controller registration remains visible via the live registration probe.
    pub fn run_with_startup(
        mut self,
        shutdown: Arc<AtomicBool>,
        started: impl FnOnce(),
    ) -> Result<(), NodeError> {
        struct BackgroundLinkDriver {
            handle: keel_runtime::SourceHandle,
            rt: Runtime,
        }
        impl Drop for BackgroundLinkDriver {
            fn drop(&mut self) {
                self.handle.detach();
                self.rt.shutdown();
            }
        }

        // If `link` is a runtime-mode `Link` without an active external `LinkSource`, host it on a
        // dedicated background thread so keepalive/ping frames continue flowing during long
        // synchronous `build_workload` model loads. Wait for `attach` to complete on that thread
        // before sending any control traffic to prevent a startup race with `Link::poll`.
        let _bg_link_driver = match self.link.runtime_source(|_, _| Flow::Idle) {
            Ok(src) => {
                let rt = Runtime::builder()
                    .add_loop(self.link_loop.clone())
                    .build()
                    .map_err(|e| {
                        NodeError::Registration(format!("build node link runtime failed: {e}"))
                    })?;
                let loop_handle = rt.loop_handle(LoopId(0));
                let handle = loop_handle.attach_blocking(src).map_err(|e| {
                    NodeError::Registration(format!("attach node link failed: {e}"))
                })?;
                self.link_driven_externally = true;
                Some(BackgroundLinkDriver { handle, rt })
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                self.link_driven_externally = true;
                None
            }
            Err(_) => None,
        };

        started();
        self.run_sessions(shutdown)
    }
}

/// The application, workload loop and standby loop share one monotonic deadline.
#[derive(Clone)]
struct Termination {
    signal: Arc<AtomicBool>,
    timeout: Duration,
    deadline: Arc<OnceLock<Instant>>,
}

impl Termination {
    fn new(signal: Arc<AtomicBool>, timeout: Duration) -> Self {
        Self {
            signal,
            timeout,
            deadline: Arc::default(),
        }
    }

    fn requested(&self) -> bool {
        self.signal.load(Ordering::Acquire)
    }

    fn remaining(&self) -> Option<Duration> {
        if !self.requested() {
            return None;
        }
        let deadline = self.deadline.get_or_init(|| {
            let now = Instant::now();
            now.checked_add(self.timeout).unwrap_or(now)
        });
        Some(deadline.saturating_duration_since(Instant::now()))
    }

    fn expired(&self) -> bool {
        self.remaining().is_some_and(|d| d.is_zero())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_multithread::{LaneConfig, PoolConfig};
    use keel_router::wire::AssignNodeSpecCmd;

    struct BlockStartup;

    impl AgentObserver for BlockStartup {
        fn starting(&self, _: u64, cancel: &AtomicBool) -> Result<(), String> {
            let deadline = Instant::now() + Duration::from_secs(2);
            while !cancel.load(Ordering::Acquire) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            Err("startup stopped".into())
        }
        fn event(&self, _: AgentEvent) {}
    }
    impl WorkloadFactory for BlockStartup {
        fn build_workload(
            &self,
            _: &NodeAssignment,
            _: &WorkloadContext<'_>,
        ) -> Result<BuiltNodeWorkload, String> {
            unreachable!()
        }
    }

    #[test]
    fn newer_assignment_interrupts_startup_for_the_current_incarnation() {
        let link = Link::new(keel_link::LinkConfig {
            name: "starting".into(),
            ..Default::default()
        })
        .unwrap();
        let router = link.endpoint("router", EndpointOpts::default()).unwrap();
        let pool = Pool::new(PoolConfig {
            threads: 1,
            lanes: vec![LaneConfig::new("stream")],
            ..Default::default()
        })
        .unwrap();
        let mut agent = NodeAgent::new(
            NodeAgentConfig::new("worker", router.addr(), "127.0.0.1:0"),
            link.clone(),
            Fabric::new(Default::default()).unwrap(),
            Arc::default(),
            pool.clone(),
            pool.lane("stream").unwrap(),
            Arc::new(BlockStartup),
        )
        .unwrap()
        .with_observer(Arc::new(BlockStartup));
        let node_id = NodeId(1);
        for (incarnation, generation) in [(3, 1), (2, 3), (3, 2)] {
            router
                .send(
                    agent.endpoint().addr(),
                    &ASSIGN_NODE_SPEC,
                    AssignNodeSpecCmd {
                        node_id,
                        incarnation: IncarnationId(incarnation),
                        assignment: NodeAssignment {
                            generation,
                            ..Default::default()
                        },
                    },
                    SendOpts::default(),
                )
                .unwrap();
        }
        link.poll();
        let mut interrupted = None;
        let termination = Termination::new(Arc::default(), Duration::from_secs(5));
        assert!(
            agent
                .build_assignment(
                    node_id,
                    IncarnationId(3),
                    &NodeAssignment {
                        generation: 1,
                        ..Default::default()
                    },
                    &termination,
                    &mut interrupted
                )
                .is_err()
        );
        assert!(
            matches!(interrupted, Some(ActiveRunOutcome::Reassign(next)) if next.generation == 2)
        );
    }
}
