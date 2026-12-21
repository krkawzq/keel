use super::{
    DeepseekV41, Policy,
    engine::{DeepSeekV41EngineSpec, compose_deepseek_v41_replica},
    serving::{
        DeepSeekV41VllmSlaveConfig, bind_vllm_deepseek_v41_session, spawn_vllm_deepseek_v41_session,
    },
    tokens,
};
use crate::custom::serving::{self, BackendOptions, ReplicaPlan};
use keel_engine::{Layouts, Replica, ReplicaBuilder};
use keel_node::{ManagedReplicaSpec, ReplicaGroup};
use keel_transport::Fabric;
use serde_json::json;
use std::{fs, path::Path, sync::Arc};

use crate::custom::config::{ByteSize, Profile};
use serde::{Deserialize, Serialize};
use std::{env, path::PathBuf};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Deployment;

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelOptions {
    pub engram_staging_bytes: Option<ByteSize>,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ReplicaOptions {
    pub elastic_pd: bool,
    pub prefill_bf16_attn_proj: bool,
    pub enable_cuda_graph: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Hardware {
    pub engram_uds: Option<PathBuf>,
    pub python_bin: PathBuf,
    pub vllm_keel_dir: PathBuf,
}
impl Default for Hardware {
    fn default() -> Self {
        let python_bin = env::var_os("KEEL_VLLM_PYTHON")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("python3"));
        let vllm_keel_dir = env::var_os("KEEL_VLLM_REPO")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));

        Self {
            engram_uds: None,
            python_bin,
            vllm_keel_dir,
        }
    }
}
/// Per-rank bytes for one fixed host Frontier Group.
pub const DEEPSEEK_V41_FLASH_FRONTIER_GROUP_BYTES_PER_RANK: u64 = 2_975_680;

/// Node-wide bytes for one fixed host Frontier Group aggregated across `tp` ranks.
pub const fn deepseek_v41_flash_frontier_group_bytes(tp: u32) -> u64 {
    DEEPSEEK_V41_FLASH_FRONTIER_GROUP_BYTES_PER_RANK.saturating_mul(tp as u64)
}

impl Profile for Deployment {
    const MODEL_ID: &'static str = "deepseek-flash";
    const NAMESPACE: &'static str = "deepseek_v41";
    fn min_frontier_group_bytes(tp: u32) -> Option<u64> {
        Some(deepseek_v41_flash_frontier_group_bytes(tp.max(1)))
    }
    const ASSIGNMENT_OPTIONS: &'static [&'static str] = &["engram_staging_bytes"];
    type ModelOptions = ModelOptions;
    type ReplicaOptions = ReplicaOptions;
    type Hardware = Hardware;
    fn describe(local: &Hardware, inventory: &mut keel_router::HardwareInventory) {
        if let Some(path) = &local.engram_uds {
            inventory.extensions.insert(
                "deepseek_v41.engram_uds".into(),
                path.to_string_lossy().into_owned(),
            );
        }
    }
}

impl serving::Deployment for Deployment {
    type Model = DeepseekV41;
    fn migration_profile(
        cfg: &keel_serving::config::MasterConfig<Self>,
    ) -> Result<Box<dyn keel_migrate::host::HostProfile>, String> {
        super::migration::profile(cfg)
    }
    const COMMAND: &'static str = "keel-deepseek-v41-serve";
    const BACKEND: &'static str = "vllm.keel";
    const HAS_AUXILIARY_HOST: bool = true;
    const SUPPORTS_ROLE_RESTART: bool = true;

    fn sse_extension() -> Result<Option<Arc<dyn keel_gateway::SseExtension>>, String> {
        let pacing = crate::relay::OutputPacing::from_env().map_err(|e| e.to_string())?;
        Ok(Some(Arc::new(pacing)))
    }

    fn register_transfers(layouts: &Layouts) -> Result<(), String> {
        super::serving::register_packings(layouts).map_err(|e| e.to_string())?;
        layouts
            .register_planner(Arc::new(keel_engine::transfer::ContiguousShards))
            .map_err(|e| e.to_string())
    }

    fn provisional_replicas(
        gpu_numas: &[Option<u16>],
    ) -> Vec<keel_runtime::affinity::ReplicaAffinityRequest> {
        let width = if gpu_numas.len().is_multiple_of(4) {
            4
        } else {
            gpu_numas.len()
        };
        keel_serving::process::replica_affinity(gpu_numas.chunks(width))
    }

    fn profile_startup() -> bool {
        super::serving::profile_startup()
    }

    fn load(path: &Path, id: &str, _: &ModelOptions) -> Result<DeepseekV41, String> {
        DeepseekV41::load(
            path,
            Policy {
                id: id.to_owned(),
                ..Policy::default()
            },
        )
        .map_err(|e| e.to_string())
    }
    fn initial_domain(_model: &Self::Model, page_tokens: u32) -> keel_engine::Domain {
        super::serving_codec::deepseek_v41_full_cache_domain(0, page_tokens)
    }
    fn generation_defaults(model: Option<&DeepseekV41>) -> Option<serde_json::Value> {
        Some(json!(model.map(|m| m.policy.clone()).unwrap_or_default()))
    }
    fn prepare_generation(
        model: Option<Arc<DeepseekV41>>,
        settings: serde_json::Value,
    ) -> Result<Option<Arc<keel_preprocess::PrepareRequest>>, String> {
        keel_serving::generation::prepare_with(
            model,
            settings,
            |policy: &Policy| {
                if [
                    policy.max_tokens,
                    policy.default_chat_tokens,
                    policy.default_thinking_tokens,
                    policy.default_max_effort_tokens,
                ]
                .contains(&0)
                {
                    return Err("generation token limits must be positive".into());
                }
                policy.schema_limits.validate()?;
                Ok(())
            },
            |model, mut policy| {
                policy.id.clone_from(&model.policy.id);
                Ok(policy)
            },
            DeepseekV41::prepare_with,
        )
    }
    fn media_units(input: keel_qos::cost::MediaWork<'_>) -> u64 {
        super::qos::vision_patches(input)
    }
    fn extra_usage() -> &'static str {
        "    --python-bin <PATH>              Python interpreter for the engine
    --vllm-keel-dir <PATH>           vLLM checkout containing vllm.keel
    --engram-uds <PATH>              Local Engram host socket
    --engram-staging-bytes <SIZE>    Staging capacity per replica
    --prefill-bf16-attn-proj         Use BF16 attention projections for prefill
    --enable-cuda-graph              Enable CUDA graph execution"
    }
    fn parse_option(
        opts: &mut BackendOptions<Self>,
        flag: &str,
        args: &mut std::vec::IntoIter<String>,
    ) -> Result<(), String> {
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag {
            "--python-bin" => opts.hardware.python_bin = value()?.into(),
            "--vllm-keel-dir" => opts.hardware.vllm_keel_dir = value()?.into(),
            "--engram-uds" => opts.hardware.engram_uds = Some(value()?.into()),
            "--engram-staging-bytes" => {
                opts.model.engram_staging_bytes =
                    Some(ByteSize::parse(&value()?).map_err(|e| format!("{flag}: {e}"))?)
            }
            "--prefill-bf16-attn-proj" => opts.replica.prefill_bf16_attn_proj = true,
            "--enable-cuda-graph" => opts.replica.enable_cuda_graph = true,
            _ => return Err(format!("unknown argument '{flag}' (try --help)")),
        }
        Ok(())
    }
    fn validate_plan(plan: &ReplicaPlan<Self>) -> Result<(), String> {
        let group = &plan.execution.group;
        if !plan.mock
            && (group.distributed()
                || group.parallelism.pp != 1
                || group.parallelism.dcp != 1
                || !group.parallelism.axes.is_empty()
                || !group.collectives.is_empty()
                || group.world_size() != group.parallelism.tp as usize
                || (!plan.dry_run && plan.devices.len() != group.world_size()))
        {
            return Err(
                "DeepSeek step backend requires a single local tensor-parallel group".into(),
            );
        }
        Ok(())
    }

    fn configure_mock(
        _plan: &ReplicaPlan<Self>,
        mock: &mut keel_engine_mock::MockConfig,
    ) -> Result<(), String> {
        use keel_engine_protocol::*;
        mock.extensions.push(ExtensionDescriptor {
            namespace: "vendor.deepseek_v41".into(),
            name: "reasoning".into(),
            schema_digest: super::serving_codec::reasoning_digest().to_owned(),
            scope: ExtensionScope::Generation,
            direction: ExtensionDirection::NodeToEngine,
            cardinality: ExtensionCardinality::Singleton,
            required: true,
            max_bytes: 12,
            control_mutating: false,
            control_fd_arity: (0, 0),
        });
        Ok(())
    }

    fn compose_mock(p: &ReplicaPlan<Self>, builder: ReplicaBuilder) -> Result<Replica, String> {
        compose_deepseek_v41_replica(
            builder,
            &DeepSeekV41EngineSpec {
                engram_uds: p.backend.hardware.engram_uds.clone(),
                engram_staging_bytes: staging(p)?,
                enable_vision: p.enable_vision,
                media_buffer_bytes: p.media_buffer_bytes,
                ..Default::default()
            },
        )
        .map_err(|e| e.to_string())
    }
    fn launch(
        p: &ReplicaPlan<Self>,
        fabric: &Arc<Fabric>,
        layouts: &Arc<Layouts>,
        caches: &mut keel_node::CachePartitions,
    ) -> Result<ManagedReplicaSpec, String> {
        let cfg = slave_config(p)?;
        let spawned = spawn_vllm_deepseek_v41_session(&cfg, layouts).map_err(|e| e.to_string())?;
        let cache = caches.resolve(spawned.capabilities());
        bind_vllm_deepseek_v41_session(spawned, fabric, layouts, Some(cache))
            .map(|(spec, _)| spec)
            .map_err(|e| e.to_string())
    }
    fn launch_group(
        plans: &[ReplicaPlan<Self>],
        fabric: &Arc<Fabric>,
        layouts: &Arc<Layouts>,
    ) -> Result<Option<ReplicaGroup>, String> {
        Self::launch_group_with_partitions(plans, fabric, layouts, |_| {})
    }
    fn launch_group_with_partitions(
        plans: &[ReplicaPlan<Self>],
        fabric: &Arc<Fabric>,
        layouts: &Arc<Layouts>,
        negotiated: impl FnOnce(&keel_node::CachePartitions),
    ) -> Result<Option<ReplicaGroup>, String> {
        let group = ReplicaGroup::launch_parallel_with_partitions(
            plans,
            |p| &p.ep_name,
            |p| {
                let cfg = slave_config(p)?;
                let spawned =
                    spawn_vllm_deepseek_v41_session(&cfg, layouts).map_err(|e| e.to_string())?;
                let caps = spawned.capabilities().clone();
                Ok((spawned, caps))
            },
            |mut spawned, cache, ready| {
                spawned.client.notify_before_prepare(ready);
                let (spec, _cache) =
                    bind_vllm_deepseek_v41_session(spawned, fabric, layouts, Some(cache))
                        .map_err(|e| e.to_string())?;
                Ok(spec)
            },
            |spawned| {
                spawned.shutdown();
            },
            negotiated,
        )?;
        Ok(Some(group))
    }
    fn role_restart_plan(
        p: &ReplicaPlan<Self>,
        previous: Option<&keel_engine_protocol::SpawnConfig>,
    ) -> Result<Option<keel_engine::RoleRestartPlan>, String> {
        let cfg = slave_config(p)?;
        let engram_meta_path = previous.and_then(|spawn| {
            spawn
                .env
                .iter()
                .find(|(key, _)| key == "KEEL_DEEPSEEK_V41_ENGRAM_META")
                .map(|(_, path)| path.as_str())
        });
        let spawn = cfg
            .build_spawn_config(engram_meta_path)
            .map_err(|e| e.to_string())?;
        let media = cfg.build_media_component(p.vision);
        Ok(Some(keel_engine::RoleRestartPlan {
            profiles: cfg.profile_settings(),
            spawn,
            policy: Box::new(cfg.launch.batch_policy()),
            components: media
                .into_iter()
                .map(|c| Box::new(c) as Box<dyn keel_engine::ReplicaComponent>)
                .collect(),
        }))
    }
    fn write_mock(dir: &Path) -> Result<(), String> {
        let (config, tokenizer) = mock_checkpoint();
        fs::write(dir.join("config.json"), config)
            .map_err(|e| format!("write synthetic config.json: {e}"))?;
        fs::write(dir.join("tokenizer.json"), tokenizer)
            .map_err(|e| format!("write synthetic tokenizer.json: {e}"))
    }
}

pub(super) fn mock_checkpoint() -> (Vec<u8>, Vec<u8>) {
    let specials = [
        tokens::BOS,
        tokens::EOS,
        tokens::THINK,
        tokens::ASSISTANT,
        tokens::DSML,
        tokens::IMAGE,
        tokens::SYSTEM,
        tokens::USER,
        tokens::REMINDER,
        "<｜action｜>",
        "<｜query｜>",
        "<｜authority｜>",
        "<｜domain｜>",
        "<｜title｜>",
        "<｜read_url｜>",
        tokens::END_THINK,
    ];

    let tokenizer_json = crate::custom::tokenize::mock_tokenizer(&specials);
    let config_json = json!({
        "model_type": "deepseek_v41",
        "bos_token_id": 256,
        "eos_token_id": 257,
        "image_token_id": 261,
        "text_config": {
            "vocab_size": 256 + specials.len(),
            "max_position_embeddings": 8192
        },
        "vision_config": {
            "patch_size": 14,
            "downsample_ratio": 2,
            "max_image_tokens": 64,
            "min_pixels": 784,
            "max_wh_ratio": 4.0
        }
    });
    (
        serde_json::to_vec_pretty(&config_json).unwrap(),
        serde_json::to_vec(&tokenizer_json).unwrap(),
    )
}
fn slave_config(p: &ReplicaPlan<Deployment>) -> Result<DeepSeekV41VllmSlaveConfig, String> {
    let mut cfg = DeepSeekV41VllmSlaveConfig {
        elastic_pd: p.backend.replica.elastic_pd,
        launch: crate::custom::vllm::LaunchConfig::from_plan(
            p,
            &p.backend.hardware.python_bin,
            &p.backend.hardware.vllm_keel_dir,
        ),
        enable_vision: p.enable_vision,
        media_buffer_bytes: p.media_buffer_bytes,
        prefill_bf16_attn_proj: p.role.can_prefill() && p.backend.replica.prefill_bf16_attn_proj,
        enable_cuda_graph: p.backend.replica.enable_cuda_graph,
        engram_uds: p.backend.hardware.engram_uds.clone(),
        engram_staging_bytes: staging(p)?,
        reusable_frontier: p.reusable_frontier,
    };
    cfg.apply_elastic_envelope();
    if cfg.elastic_pd && p.backend.model.engram_staging_bytes.is_none() {
        // Bind sizes the persistent ring from the negotiated full envelope.
        cfg.engram_staging_bytes = 0;
    }
    Ok(cfg)
}

fn staging(p: &ReplicaPlan<Deployment>) -> Result<usize, String> {
    Ok(compute_engram_staging_bytes(
        p.max_batch_tokens,
        p.backend
            .model
            .engram_staging_bytes
            .map(ByteSize::as_usize)
            .transpose()?,
        p.mock,
        p.dry_run,
        p.backend.hardware.engram_uds.is_some(),
    ))
}
/// Worst-case per-token Engram staging payload including the mask alignment reserve.
const ENGRAM_BYTES_PER_TOKEN_EST: usize = 2 * 24 * 272 + 64;
/// Default staging ring depth covering `max_queue_depth` up to 4 plus one spare slot.
const ENGRAM_DEFAULT_RING_SLOTS: usize = 5;
/// Minimum automatic Engram staging ring size for full-scale deployments.
const ENGRAM_DEFAULT_MIN_BYTES: usize = 256 << 20;

fn compute_engram_staging_bytes(
    max_batch_tokens: u32,
    explicit: Option<usize>,
    mock: bool,
    dry_run: bool,
    has_engram_uds: bool,
) -> usize {
    let min_for_batch = (max_batch_tokens.max(1) as usize)
        .saturating_mul(ENGRAM_BYTES_PER_TOKEN_EST)
        .saturating_mul(ENGRAM_DEFAULT_RING_SLOTS)
        .next_multiple_of(1 << 20)
        .max(ENGRAM_DEFAULT_MIN_BYTES);
    match explicit {
        Some(val) => {
            if !mock && !dry_run && has_engram_uds && val < min_for_batch {
                eprintln!(
                    "keel-deepseek-v41-serve: warning: engram_staging_bytes ({val} B) is below the recommended minimum ({min_for_batch} B) for max_batch_tokens {max_batch_tokens}",
                );
            }
            val
        }
        None => min_for_batch,
    }
}

#[test]
fn engram_staging_bytes_scales_with_max_batch_tokens() {
    let size = |n, bytes| compute_engram_staging_bytes(n, bytes, false, false, false);
    let b4k = size(4096, None);
    assert!(b4k >= 256 << 20);
    assert!(b4k >= 2 * 4096 * 24 * 272 * 5);
    assert!(b4k.is_multiple_of(1 << 20));
    assert!(size(8192, None) >= 2 * 8192 * 24 * 272 * 5);
    assert_eq!(size(8192, Some(128 << 20)), 128 << 20);
}

#[test]
fn template_assigner_and_deepseek_v41_role_restart_plan_rebuild_target_role_config() {
    use crate::custom::config::{AssignedReplicaExtra, MasterConfig, TemplateAssigner};
    use crate::custom::serving::{Deployment as DeploymentTrait, ReplicaPlan};
    use keel_router::{NodeAssigner, NodeId, NodeLifecycle, NodeState, ReplicaRole, TierId};
    use std::collections::BTreeMap;
    use std::time::{Duration, Instant};

    let toml = r#"
        [model]
        idle_gpu_utilization = 0.95
        model_id = "deepseek-flash"
        page_tokens = 64

        [roles.prefill]
        available_kv_bytes="44GiB"
        parallelism = { tp = 4 }
        max_seqs = 16
        max_batch_tokens = 8192
        prefill_chunk = 4096
        enable_vision = true
        prefill_bf16_attn_proj = true
        enable_cuda_graph = false
        handoff_slots = 16

        [roles.decode]
        available_kv_bytes="62GiB"
        idle_gpu_utilization = 0.0
        parallelism = { tp = 4 }
        max_seqs = 128
        max_batch_tokens = 2048
        enable_vision = false
        prefill_bf16_attn_proj = false
        enable_cuda_graph = true
        adaptive_spec_widths = [[32, 3], [128, 1]]
        handoff_slots = 16

        [roles.nodes.node-p0]
        role = "prefill"
        parallelism = { tp = 4 }
        max_seqs = 24
        max_batch_tokens = 8192
        prefill_coalesce_ms = 3
        max_prefill_late_rows = 768
        enable_vision = true
        handoff_slots = 24
    "#;
    let master = MasterConfig::<Deployment>::from_toml_str(toml).unwrap();
    let assigner = TemplateAssigner::from_master_config(&master);
    let node = NodeState {
        id: NodeId(1),
        name: "node-p0".into(),
        proc_name: "node-p0".into(),
        control_addr: None,
        peer: None,
        control_ep: "ctrl".into(),
        link_addr: None,
        transport_peer_addr: "loopback:p0".into(),
        host_mem_bytes: 0,
        last_heartbeat: Instant::now(),
        replica_ids: vec![],
        host_pool_ids: vec![],
        region_ids: vec![],
        healthy: true,
        incarnation: Default::default(),
        lifecycle: NodeLifecycle::Active,
        labels: BTreeMap::new(),
        role_hint: None,
        inventory: None,
        assignment: None,
        assignment_generation: 1,
    };

    // Node override applies when restarting into its matching role (Prefill),
    // while switching to Decode resolves the `[roles.decode]` template.
    let prefill_json = assigner
        .role_extra_config(&node, ReplicaRole::Prefill)
        .expect("prefill template");
    let prefill_extra: AssignedReplicaExtra<Deployment> =
        serde_json::from_str(&prefill_json).unwrap();
    assert_eq!(prefill_extra.prefill_available_kv_bytes, Some(44 << 30));
    assert_eq!(prefill_extra.decode_available_kv_bytes, Some(62 << 30));
    assert_eq!(prefill_extra.idle_gpu_utilization, Some(0.95));
    for (model, expected) in [(None, 0.0), (Some(0.800000001), 0.800000001)] {
        let mut updated = master.clone();
        updated.model.idle_gpu_utilization = model;
        let current = TemplateAssigner::from_master_config(&updated);
        let raw = current
            .role_extra_config(&node, ReplicaRole::Prefill)
            .unwrap();
        let extra: AssignedReplicaExtra<Deployment> = serde_json::from_str(&raw).unwrap();
        assert_eq!(extra.idle_gpu_utilization, Some(expected));
    }
    assert_eq!(prefill_extra.max_seqs, 24);
    assert!(prefill_extra.enable_vision);

    let decode_json = assigner
        .role_extra_config(&node, ReplicaRole::Decode)
        .expect("decode template");
    let decode_extra: AssignedReplicaExtra<Deployment> =
        serde_json::from_str(&decode_json).unwrap();
    assert_eq!(decode_extra.idle_gpu_utilization, Some(0.0));
    assert_eq!(decode_extra.max_seqs, 128);
    assert!(!decode_extra.enable_vision);
    assert!(decode_extra.backend.enable_cuda_graph);
    assert_eq!(decode_extra.adaptive_spec_widths, vec![(32, 3), (128, 1)]);
    assert!(
        assigner
            .role_extra_config(&node, ReplicaRole::Hybrid)
            .is_none()
    );

    for role in [Some("both".to_owned()), None] {
        let mut config = master.clone();
        config.roles.nodes.get_mut("node-p0").unwrap().role = role;
        let assigner = TemplateAssigner::from_master_config(&config);
        let mut hinted = node.clone();
        hinted.role_hint = Some("both".into());
        for target in [ReplicaRole::Prefill, ReplicaRole::Decode] {
            let raw = assigner.role_extra_config(&hinted, target).unwrap();
            let extra: AssignedReplicaExtra<Deployment> = serde_json::from_str(&raw).unwrap();
            assert_eq!(extra.max_seqs, 24);
        }
    }

    // Build RoleRestartPlan for both Prefill and Decode and inspect SpawnConfig + MediaComponent.
    let prefill_plan = ReplicaPlan::<Deployment> {
        speculation: None,
        backend: BackendOptions {
            hardware: Hardware::default(),
            model: ModelOptions::default(),
            replica: prefill_extra.backend.clone(),
        },
        checkpoint: PathBuf::from("/tmp/nonexistent-deepseek-v41"),
        model_id: "deepseek-flash".into(),
        role: ReplicaRole::Prefill,
        tier: None,
        ep_name: "p0".into(),
        execution: keel_router::MemberAssignment::local(4, vec![]),
        devices: vec!["0".into(), "1".into(), "2".into(), "3".into()],
        page_tokens: 64,
        max_seqs: prefill_extra.max_seqs,
        max_batch_tokens: prefill_extra.max_batch_tokens,
        available_kv_bytes: Some(64 << 30),
        prefill_available_kv_bytes: None,
        decode_available_kv_bytes: None,
        handoff_slots: 24,
        enable_vision: true,
        vision: Default::default(),
        media_buffer_bytes: 16 << 20,
        dry_run: true,
        mock: false,
        no_draft: false,
        spec_width: 0,
        adaptive_spec_widths: vec![],
        kv_backing: None,
        idle_gpu_utilization: Some(0.95),
        hardware_idle_gpu_utilization: None,
        model_idle_gpu_utilization: Some(0.95),
        prefill_chunk: 4096,
        lookahead: true,
        reusable_frontier: true,
        startup_timeout: Duration::from_secs(60),
        cpu_affinity: Some(vec![0, 1, 2, 3]),
        rank_cpusets: vec!["0".into(), "1".into(), "2".into(), "3".into()],
        hardware_gpudirect: false,
        assigned_extra: prefill_extra,
    };
    let policy = slave_config(&prefill_plan).unwrap().launch.batch_policy();
    assert_eq!(policy.prefill_coalesce_window, Duration::from_millis(3));
    assert_eq!(policy.max_prefill_late_rows, 768);
    let mut previous = keel_engine_protocol::SpawnConfig::new("python");
    previous.env.push((
        "KEEL_DEEPSEEK_V41_ENGRAM_META".into(),
        "/tmp/engram.json".into(),
    ));
    let p_restart = Deployment::role_restart_plan(&prefill_plan, Some(&previous))
        .unwrap()
        .expect("prefill restart plan");
    assert_eq!(p_restart.components.len(), 1);
    assert!(p_restart.spawn.args.contains(&"--enable-vision".to_owned()));
    assert!(
        p_restart
            .spawn
            .args
            .contains(&"--idle-gpu-utilization".to_owned())
    );
    assert!(p_restart.spawn.args.contains(&"0.95".to_owned()));
    assert!(p_restart.spawn.args.contains(&"24".to_owned()));
    assert!(
        !p_restart
            .spawn
            .args
            .contains(&"--enable-cuda-graph".to_owned())
    );
    assert!(
        p_restart
            .spawn
            .env
            .iter()
            .any(|(k, v)| k == "CUDA_VISIBLE_DEVICES" && v == "0,1,2,3")
    );
    assert!(
        p_restart
            .spawn
            .env
            .iter()
            .any(|(k, v)| k == "KEEL_DEEPSEEK_V41_ENGRAM_META" && v == "/tmp/engram.json")
    );

    let decode_plan = ReplicaPlan::<Deployment> {
        backend: BackendOptions {
            replica: decode_extra.backend.clone(),
            ..prefill_plan.backend.clone()
        },
        role: ReplicaRole::Decode,
        tier: Some(TierId::new("default")),
        max_seqs: decode_extra.max_seqs,
        max_batch_tokens: decode_extra.max_batch_tokens,
        enable_vision: false,
        adaptive_spec_widths: decode_extra.adaptive_spec_widths.clone(),
        prefill_chunk: 0,
        idle_gpu_utilization: crate::custom::config::resolve_idle_gpu_utilization(
            prefill_plan.hardware_idle_gpu_utilization,
            decode_extra.idle_gpu_utilization,
            prefill_plan.model_idle_gpu_utilization,
        ),
        assigned_extra: decode_extra,
        ..prefill_plan
    };
    let d_restart = Deployment::role_restart_plan(&decode_plan, Some(&previous))
        .unwrap()
        .expect("decode restart plan");
    assert!(
        !d_restart
            .spawn
            .args
            .iter()
            .any(|a| a == "--idle-gpu-utilization")
    );
    assert!(d_restart.components.is_empty());
    assert!(!d_restart.spawn.args.contains(&"--enable-vision".to_owned()));
    assert!(
        d_restart
            .spawn
            .args
            .contains(&"--enable-cuda-graph".to_owned())
    );
    assert!(d_restart.spawn.args.contains(&"128".to_owned()));
    assert_eq!(
        d_restart.policy.adaptive_spec_widths(),
        &[(32, 3), (128, 1)]
    );
}
