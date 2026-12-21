//! Shared serving modes for a statically selected model and backend.
mod cli;
mod execution;
mod handoff;
mod launch;
mod lifecycle;
mod live;
mod master;
mod node;
mod observability;
mod preprocess;
mod settings;
mod standalone;
mod tiers;
mod workload;
use super::config::{
    AssignedModelConfig, AssignedPreprocessExtra, ChunkCacheConfig, GatewayConfig, MasterConfig,
    NodeConfig, NodeHardwareConfig, Profile, TemplateAssigner,
};
use super::qos::ServiceConfig;
use cli::*;
use keel_gateway::handler::{GenerationGatewayConfig, GenerationGatewayHandler};
use keel_node::RenderOutputFactory;
use keel_node::execution::Execution;
use keel_preprocess::{JobEncoder, ModelPreprocessor};
use keel_qos::QosPolicy;
pub use launch::ReplicaPlan;
use launch::{cli_plans, launch_fleet, managed_plans};
use lifecycle::Control;
pub use lifecycle::{BoundEndpoints, Recording, Serving, ServingHandle, ServingShutdown};
use master::*;
use node::*;
use preprocess::{WorkerHost, WorkerPlan};
pub use settings::{KvBackingMode, NodeRole, ServeMode, StandaloneConfig, StoragePoolSpec};
use standalone::*;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc as std_mpsc;
use std::thread;
use std::time::{Duration, Instant};
use workload::*;

use keel_engine::{Layouts, PersistentCapacity};
use keel_gateway::{
    AdminHttpConfig, AdminHttpServer, HttpConfig, HttpServer, ReqIdGenerator, ResponseStreamMux,
    RouterBridge, WorkerTarget,
};
use keel_link::{Addr, EndpointOpts, Link, LinkAddr, LinkConfig};
use keel_node::connect::{build_fabric, dial_router};
use keel_node::{
    BuiltNodeWorkload, HostPoolAttachment, HostTierPlan, NodeAgent, NodeAgentConfig, NodeControl,
    NodeMaster, NodeMasterConfig, PoolBuilder, StoragePoolAttachment, StreamOutputFactory,
    WorkloadContext, WorkloadFactory, WorkloadOptions,
};
use keel_router::{
    LeadStepHandoffPolicy, NodeAssignment, PrefillAssemblyConfig, Router, RouterConfig,
    RouterEndpoint, RouterSource, StorageScope, TierId,
};
use keel_runtime::sync::oneshot;
use keel_runtime::{Flow, LoopHandle, Source, SourceHandle};
use keel_stream::StreamConfig;
use keel_transport::Fabric;
use parking_lot::Mutex;

/// Settings are typed by the deployment. Only model and replica options travel
/// over the control plane.
#[derive(Debug, Clone, Default)]
pub struct BackendOptions<D: Profile> {
    pub model: D::ModelOptions,
    pub replica: D::ReplicaOptions,
    pub hardware: D::Hardware,
}

/// Backend entry points run during configuration and startup. Requests use the
/// model's existing rendering, tokenization and job encoding interfaces.
pub trait Deployment: Profile {
    type Model: JobEncoder;
    /// Select the application-owned wire contract only for an explicit handoff.
    fn migration_profile(
        _cfg: &MasterConfig<Self>,
    ) -> Result<Box<dyn keel_migrate::host::HostProfile>, String> {
        Err("deployment does not support master migration".into())
    }
    /// Construct one stateful handler per embedded hook on master startup.
    fn embedded_hook(
        _cfg: &MasterConfig<Self>,
        name: &str,
    ) -> Result<Box<dyn crate::hooks::Hook>, String> {
        Err(format!("unknown embedded hook {name}"))
    }

    /// Create one local handler per subscription for the lifetime of this service.
    fn lifecycle_hook(
        _role: crate::hooks::ServiceRole,
        name: &str,
    ) -> Result<Box<dyn crate::hooks::LifecycleHook>, String> {
        Err(format!("unknown lifecycle handler {name}"))
    }

    /// Called only by the master. A deployment may supply its own durable history store.
    fn history_backend(
        cfg: &MasterConfig<Self>,
    ) -> Result<Option<Arc<dyn keel_history::Backend>>, String> {
        cfg.observability
            .clickhouse
            .clone()
            .map(|config| {
                keel_history::ClickHouse::new(config)
                    .map(|db| Arc::new(db) as Arc<dyn keel_history::Backend>)
            })
            .transpose()
    }

    /// Register all model-specific planners before allocating or exporting pools.
    fn register_transfers(layouts: &Layouts) -> Result<(), String> {
        layouts
            .register_planner(Arc::new(keel_engine::transfer::ContiguousShards))
            .map_err(|e| e.to_string())
    }
    const COMMAND: &'static str;
    const BACKEND: &'static str = "custom";
    /// Reserve a disjoint CPU set for a deployment-owned process on the node.
    const HAS_AUXILIARY_HOST: bool = false;

    /// Reserve rank CPUs before a managed assignment supplies exact placements.
    /// By default each contiguous run of devices with the same NUMA locality
    /// shares one provisional CPU budget.
    fn provisional_replicas(
        gpu_numas: &[Option<u16>],
    ) -> Vec<keel_runtime::affinity::ReplicaAffinityRequest> {
        crate::process::replica_affinity(gpu_numas.chunk_by(|a, b| a == b))
    }

    /// Enable launch timings for the deployment's workload and engine startup.
    fn profile_startup() -> bool {
        false
    }

    fn load(path: &Path, id: &str, options: &Self::ModelOptions) -> Result<Self::Model, String>;
    fn initial_domain(model: &Self::Model, page_tokens: u32) -> keel_engine::Domain;

    /// Opt into live defaults for embedded and managed renderers. Only the
    /// declared JSON object is visible to the admin listener.
    fn generation_defaults(_model: Option<&Self::Model>) -> Option<serde_json::Value> {
        None
    }
    /// With no local model, validate the policy without materializing a renderer.
    fn prepare_generation(
        _model: Option<Arc<Self::Model>>,
        _settings: serde_json::Value,
    ) -> Result<Option<Arc<keel_preprocess::PrepareRequest>>, String> {
        Err("this deployment has no dynamic generation policy".into())
    }

    /// Override the portable output codec when the model sends its own parser state.
    fn output_factory(model: Arc<Self::Model>) -> Arc<dyn StreamOutputFactory> {
        Arc::new(RenderOutputFactory::new(model))
    }
    /// Optional request negotiation and SSE metadata, shared by all listener
    /// workers. Construct any external configuration once during startup.
    fn sse_extension() -> Result<Option<Arc<dyn keel_gateway::SseExtension>>, String> {
        Ok(None)
    }

    /// The deployment may install a fetcher or tighten limits on any worker.
    fn preprocess(
        _model: &Self::Model,
        _config: &mut keel_preprocess::PreprocessConfig,
    ) -> Result<(), String> {
        Ok(())
    }

    fn media_units(input: keel_qos::cost::MediaWork<'_>) -> u64 {
        input
            .spans
            .iter()
            .map(|m| u64::from(m.end_token.saturating_sub(m.start_token)))
            .sum()
    }
    /// Apply optional policy rules after group selection and before router creation.
    fn scheduling(policy: QosPolicy) -> Result<QosPolicy, String> {
        Ok(policy)
    }
    fn assigner(cfg: &MasterConfig<Self>) -> impl keel_router::NodeAssigner + 'static {
        TemplateAssigner::from_master_config(cfg)
    }
    /// Install optional cluster policies after applying managed deployment defaults.
    /// Called on the router loop at startup and when membership settings change.
    fn management(_cfg: &MasterConfig<Self>, _router: &mut Router<QosPolicy>) {}

    /// Additional standalone options accepted by `parse_option`.
    fn extra_usage() -> &'static str {
        ""
    }
    fn parse_option(
        _options: &mut BackendOptions<Self>,
        flag: &str,
        _args: &mut std::vec::IntoIter<String>,
    ) -> Result<(), String> {
        Err(format!("unknown argument '{flag}' (try --help)"))
    }
    fn write_mock(_path: &Path) -> Result<(), String> {
        Err("this model requires --model-path even in mock mode".into())
    }
    /// Complete validation of every member before allocating the first workspace.
    fn validate_plan(_plan: &ReplicaPlan<Self>) -> Result<(), String> {
        Ok(())
    }
    /// Populate backend-specific mock inputs before starting the slave thread.
    fn configure_mock(
        _plan: &ReplicaPlan<Self>,
        _mock: &mut keel_engine_mock::MockConfig,
    ) -> Result<(), String> {
        Ok(())
    }
    fn compose_mock(
        _plan: &ReplicaPlan<Self>,
        builder: keel_engine::ReplicaBuilder,
    ) -> Result<keel_engine::Replica, String> {
        builder.build().map_err(|e| e.to_string())
    }
    /// A non-coordinator participates in engine rendezvous without registering
    /// an independent endpoint. Its command must stay in the foreground.
    fn member_command(_plan: &ReplicaPlan<Self>) -> Result<std::process::Command, String> {
        Err("backend does not support distributed execution members".into())
    }
    /// Return a configured native scheduler process for a request endpoint.
    /// Returning None selects the managed step group launcher.
    fn request_spawn(
        _plan: &ReplicaPlan<Self>,
    ) -> Result<Option<keel_engine_protocol::SpawnConfig>, String> {
        Ok(None)
    }
    fn launch(
        _plan: &ReplicaPlan<Self>,
        _fabric: &Arc<Fabric>,
        _layouts: &Arc<Layouts>,
        _caches: &mut keel_node::CachePartitions,
    ) -> Result<keel_node::ManagedReplicaSpec, String> {
        Err("no engine configured for this model, use --mock".into())
    }
    /// Optional two-phase parallel group launch override (e.g. overlapping GPU weight loading).
    fn launch_group(
        _plans: &[ReplicaPlan<Self>],
        _fabric: &Arc<Fabric>,
        _layouts: &Arc<Layouts>,
    ) -> Result<Option<keel_node::ReplicaGroup>, String> {
        Ok(None)
    }

    /// An adapter may expose finalized partitions before workspace binding.
    /// The returned group must keep those exact directory owners and contracts.
    fn launch_group_with_partitions(
        plans: &[ReplicaPlan<Self>],
        fabric: &Arc<Fabric>,
        layouts: &Arc<Layouts>,
        _negotiated: impl FnOnce(&keel_node::CachePartitions),
    ) -> Result<Option<keel_node::ReplicaGroup>, String> {
        Self::launch_group(plans, fabric, layouts)
    }
    /// True when [`Self::role_restart_plan`] can rebuild supervised slave launch plans for
    /// target-template P↔D role switches (`AdminReplicaRoleReq { restart: true, .. }`).
    const SUPPORTS_ROLE_RESTART: bool = false;

    /// Builds a target-template [`keel_engine::RoleRestartPlan`] when an existing supervised
    /// replica restarts into a new role (`AdminReplicaRoleReq { restart: true, .. }`).
    /// The previous supervised launch is local to the replica. The adapter decides
    /// which backend-specific resources can survive the new assignment.
    fn role_restart_plan(
        _plan: &ReplicaPlan<Self>,
        _previous: Option<&keel_engine_protocol::SpawnConfig>,
    ) -> Result<Option<keel_engine::RoleRestartPlan>, String> {
        Ok(None)
    }
}

static NEXT_MOCK_ID: AtomicU64 = AtomicU64::new(1);

fn build_router_policy_and_config<D: Deployment>(
    cfg: &StandaloneConfig<D>,
) -> (QosPolicy, RouterConfig, Option<PrefillAssemblyConfig>) {
    let policy = QosPolicy {
        prefill: cfg.prefill,
        cost: cfg.cost.clone(),
        handoff_lead: LeadStepHandoffPolicy::new(
            cfg.handoff_select_lead_steps,
            cfg.handoff_transfer_lead_steps,
        ),
        media_units: D::media_units,
        ..QosPolicy::default()
    };
    let router_cfg = RouterConfig {
        min_gather_tokens: cfg.min_gather_tokens,
        min_frontier_branch_tokens: cfg.min_frontier_branch_tokens,
        overlap_vision_gather: true,
        reject_when_no_healthy_replicas: true,
        ..RouterConfig::default()
    };
    let prefill_assembly = Some(cfg.prefill);
    (policy, router_cfg, prefill_assembly)
}

fn assemble_router<D: Deployment>(
    model_id: Option<&str>,
    qos: &ServiceConfig,
    policy: QosPolicy,
    config: RouterConfig,
    assembly: Option<PrefillAssemblyConfig>,
) -> Result<Router<QosPolicy>, String> {
    let router = D::scheduling(policy.with_qos(qos.scheduling.clone())?)?.into_router(
        model_id.map_or(keel_qos::ModelScope::All, keel_qos::ModelScope::from),
        RouterConfig {
            physical: qos.physical,
            ..config
        },
    )?;
    let billing = super::billing::Billing::open(
        D::NAMESPACE,
        // Shared-router totals span all models. Individual chains always
        // include the actual request model in the logical key seed.
        model_id.unwrap_or("*"),
        qos.physical,
        qos.billing.clone(),
    )
    .map_err(|e| format!("open cache history: {e}"))?;
    Ok(router
        .with_prefill_assembly(assembly)
        .with_usage_policy(billing))
}

fn attach_router(
    lp: &LoopHandle,
    endpoint: RouterEndpoint<QosPolicy>,
    qos: &ServiceConfig,
) -> Result<(SourceHandle, Option<keel_router::runtime::UsageDrain>), String> {
    let source = RouterSource::new(endpoint, Duration::from_millis(5));
    if qos.billing.snapshot.save.is_some() {
        let (source, drain) = source.with_usage_drain();
        Ok((attach_service(lp, source)?, Some(drain)))
    } else {
        Ok((attach_service(lp, source)?, None))
    }
}

// A failed critical source or a drain timeout must leave the last
// successful snapshot intact. File I/O runs on the shutdown thread.
fn save_history(
    termination: Result<(), String>,
    handle: &SourceHandle,
    drain: Option<keel_router::runtime::UsageDrain>,
    timeout: Duration,
) -> Result<(), String> {
    termination?;
    if let Some(drain) = drain {
        let policy = drain
            .drain(handle, timeout)
            .map_err(|e| format!("drain cache history: {e}"))?;
        policy
            .save_snapshot()
            .map_err(|e| format!("save cache history: {e}"))?;
    }
    Ok(())
}

fn attach_service(lp: &LoopHandle, source: impl Source + Send) -> Result<SourceHandle, String> {
    let name = source.name().to_owned();
    lp.attach_blocking(source)
        .map_err(|e| format!("attach {name} on {}: {e}", lp.name()))
}

// ---------------------------------------------------------------------------
// Background CLUSTER_INFO readiness + cache_compat sync task
// ---------------------------------------------------------------------------

fn spawn_cluster_info_probe<D: Deployment>(
    handle: &LoopHandle,
    gateway: &GenerationGatewayHandler,
    model: String,
    tier: TierId,
    fixed_preprocess: bool,
    ready: Arc<AtomicBool>,
    preprocess: Option<Arc<ModelPreprocessor<D::Model>>>,
) -> keel_gateway::ClusterProbeHandle {
    let probe = keel_gateway::RouteProbe {
        model,
        tier,
        fixed_preprocess,
        ready,
    };
    probe.spawn(
        handle,
        gateway.router_bridge().clone(),
        gateway.req_ids().clone(),
        move |domain| {
            if let Some(handler) = &preprocess {
                handler.set_domain(domain.clone());
            }
        },
    )
}

// ---------------------------------------------------------------------------
// Cluster helpers (peer dialing, Fabric creation, HostPool, replica builders)
// ---------------------------------------------------------------------------

fn assign_cuda_devices(
    devices: &[String],
    total_replicas: usize,
    tp: u32,
) -> Result<Vec<Vec<String>>, String> {
    let visible;
    let devices = if devices.is_empty() && total_replicas > 1 {
        visible = parse_csv(&env::var("CUDA_VISIBLE_DEVICES").unwrap_or_default());
        if visible.is_empty() {
            return Err("multiple replicas require --cuda-devices or CUDA_VISIBLE_DEVICES".into());
        }
        visible.as_slice()
    } else if devices.is_empty() && total_replicas == 1 && tp > 0 {
        return Ok(vec![Vec::new()]);
    } else {
        devices
    };
    keel_node::devices::partition_gpus(devices, total_replicas, tp)
        .map(|groups| groups.into_iter().map(<[String]>::to_vec).collect())
}

fn default_stream_config() -> StreamConfig {
    StreamConfig {
        max_retries: 1,
        ..StreamConfig::standard()
    }
}

#[cfg(test)]
fn stream_config_for_tier(tier: &str) -> StreamConfig {
    StreamConfig {
        max_retries: 1,
        ..StreamConfig::for_tier(tier)
    }
}

fn wait_for_shutdown(
    control: &Control,
    sources: &[(&str, Option<&SourceHandle>)],
    servers: &[Option<&keel_runtime::JoinHandle<()>>],
) -> Result<(), String> {
    while !control.shutdown.is_requested() {
        control.probe_ready();
        for (name, source) in sources {
            if let Some(source) = source
                && source.is_finished()
            {
                control.shutdown.request();
                control
                    .hooks
                    .begin_stop(crate::hooks::Reason::RuntimeFailure);
                return Err(format!("critical source {name} stopped unexpectedly"));
            }
        }
        if servers.iter().flatten().any(|h| h.is_finished()) {
            control.shutdown.request();
            control
                .hooks
                .begin_stop(crate::hooks::Reason::RuntimeFailure);
            return Err("HTTP server stopped unexpectedly".into());
        }
        thread::sleep(Duration::from_millis(50));
    }
    control.hooks.begin_stop(control.shutdown.reason());
    Ok(())
}

pub use cli::{run, run_with_args};

#[derive(Debug, thiserror::Error)]
pub enum ServeError {
    #[error("error: {0}")]
    Arguments(String),
    #[error("fatal: {0}")]
    Runtime(String),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{config::Empty, text::TextModel};

    #[derive(Clone, Debug, Default)]
    pub(super) struct Fixture;
    #[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
    #[serde(default)]
    pub(super) struct FixtureOptions {
        pub fail: bool,
    }

    #[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
    #[serde(default)]
    pub(super) struct FixtureModel {
        pub host: bool,
    }

    impl Profile for Fixture {
        const MODEL_ID: &'static str = "fixture";
        type Hardware = Empty;
        type ModelOptions = FixtureModel;
        fn uses_cuda(options: &Self::ModelOptions) -> bool {
            !options.host
        }
        type ReplicaOptions = FixtureOptions;
    }

    #[test]
    fn serving_stream_flush_policy() {
        let config = default_stream_config();
        assert!(config.first_token_immediate);
        assert_eq!(config.min_tokens, 4);
        assert_eq!(config.flush, Duration::from_millis(15));
        let fast = stream_config_for_tier("fast");
        assert!(fast.first_token_immediate);
        assert_eq!(fast.min_tokens, 3);
        assert_eq!(fast.flush, Duration::from_millis(8));
        assert_eq!(stream_config_for_tier("standard"), config);
    }

    #[test]
    fn storage_is_only_configurable_on_the_master() {
        let cfg = r#"
[observability]
sample_ratio = 0.125
[observability.clickhouse]
table = "example_events"
[observability.history]
batch_size = 256
"#;
        assert!(toml::from_str::<NodeConfig<Fixture>>(cfg).is_err());
        assert!(toml::from_str::<GatewayConfig<Fixture>>(cfg).is_err());
        let master: MasterConfig<Fixture> = toml::from_str(cfg).unwrap();
        assert_eq!(master.observability.recording.sample_ratio, 0.125);
        assert_eq!(master.observability.history.batch_size, 256);
        let backend = Fixture::history_backend(&master).unwrap().unwrap();
        assert!(backend.destination().contains("example_events"));
        assert!(
            Fixture::history_backend(&MasterConfig::default())
                .unwrap()
                .is_none()
        );
    }

    impl Deployment for Fixture {
        type Model = TextModel<Self>;
        const COMMAND: &'static str = "fixture";
        fn validate_plan(plan: &ReplicaPlan<Self>) -> Result<(), String> {
            if plan.speculation.is_some_and(|s| s.chain_max_members > 8) {
                Err("unsupported fixture chain".into())
            } else {
                Ok(())
            }
        }
        fn load(_: &Path, id: &str, _: &FixtureModel) -> Result<Self::Model, String> {
            let json = keel_tokenize::mock_tokenizer(&["<end>", "<stop>"]);
            let tok = keel_tokenize::Tokenizer::from_json(&json.to_string())
                .map_err(|e| e.to_string())?;
            TextModel::new(id, tok, 64, &["<end>", "<stop>"], |_, prompt| {
                prompt.text("test<end>");
                Ok(())
            })
        }
        fn initial_domain(_model: &Self::Model, page_tokens: u32) -> keel_engine::Domain {
            keel_engine::Domain {
                cache_compat: 0,
                page_tokens,
                kinds: vec![("kv".into(), keel_engine_protocol::Coverage::EveryPage)],
            }
        }
        fn compose_mock(
            plan: &ReplicaPlan<Self>,
            builder: keel_engine::ReplicaBuilder,
        ) -> Result<keel_engine::Replica, String> {
            if plan.backend.replica.fail {
                return Err("requested composition failure".into());
            }
            builder.build().map_err(|e| e.to_string())
        }
    }
    #[test]
    fn text_model_handles_control_literals_and_context_limits() {
        use keel_render::Model;
        let model = Fixture::load(Path::new("."), "test", &FixtureModel::default()).unwrap();
        let mut req = keel_protocol::Request::default();
        let mut p = model.prepare(&req, &[]).unwrap();
        assert_eq!(p.prompt.literals, vec![4..9]);
        let job = model
            .job_parameters(&req, &mut p, 60, 64, &[256, 258])
            .unwrap();
        assert_eq!(job.max_new_tokens, 4);
        assert_eq!(job.sampling.stop_token_ids, vec![256, 257, 258]);
        assert!(job.engine_extra.is_empty());
        req.max_completion_tokens = Some(5);
        let mut p = model.prepare(&req, &[]).unwrap();
        let clamped = model.job_parameters(&req, &mut p, 60, 64, &[]).unwrap();
        assert_eq!(clamped.max_new_tokens, 4);
        assert!(model.job_parameters(&req, &mut p, 64, 64, &[]).is_err());
    }

    #[test]
    fn host_backend_plans_disjoint_endpoints_without_cuda() {
        let mut cfg = StandaloneConfig::<Fixture> {
            replicas: 2,
            ..Default::default()
        };
        cfg.backend.model.host = true;
        let plans = cli_plans(&cfg, Path::new("."), NodeRole::Both).unwrap();
        assert_eq!(
            plans.iter().map(|p| p.ep_name.as_str()).collect::<Vec<_>>(),
            ["p0", "p1", "d0", "d1"]
        );
        assert!(plans.iter().all(|p| p.devices.is_empty()));
        cfg.kv_backing = KvBackingMode::Cuda;
        assert!(cli_plans(&cfg, Path::new("."), NodeRole::Both).is_err());
    }

    use cli::parse_storage_pool;
    #[test]
    fn standalone_router_uses_only_explicit_model_constraints() {
        use keel_router::PrefillPolicy;
        for (args, allow_other) in [
            (Vec::new(), true),
            (vec!["--model-id".into(), "fixture".into()], false),
        ] {
            let cfg = parse_all_in_one_subcmd::<Fixture>(args).unwrap().unwrap();
            let (policy, router_config, assembly) = build_router_policy_and_config(&cfg);
            let router = assemble_router::<Fixture>(
                cfg.model_id_explicit.then_some(cfg.model_id.as_str()),
                &cfg.qos,
                policy,
                router_config,
                assembly,
            )
            .unwrap();
            assert!(router.policy().accepts_model("fixture"));
            assert_eq!(router.policy().accepts_model("other"), allow_other);
        }
    }

    #[test]
    fn parse_storage_pool_supports_mib_and_suffixes() {
        let p1 = parse_storage_pool("0:/srv/local/keel-kv:65536", "--storage-pool").unwrap();
        assert_eq!(p1.priority, 0);
        assert_eq!(p1.dir, PathBuf::from("/srv/local/keel-kv"));
        assert_eq!(p1.size_bytes, 65536u64 << 20);

        let p2 = parse_storage_pool("1:/srv/shared/keel-kv:64G", "--storage-pool").unwrap();
        assert_eq!(p2.priority, 1);
        assert_eq!(p2.dir, PathBuf::from("/srv/shared/keel-kv"));
        assert_eq!(p2.size_bytes, 64u64 << 30);

        let p3 = parse_storage_pool("2:/srv/data:512MiB", "--storage-pool").unwrap();
        assert_eq!(p3.priority, 2);
        assert_eq!(p3.size_bytes, 512u64 << 20);

        assert!(parse_storage_pool("bad", "--storage-pool").is_err());
        assert!(parse_storage_pool("0::64G", "--storage-pool").is_err());
        assert!(parse_storage_pool("0:/srv/local:0", "--storage-pool").is_err());
    }
}
