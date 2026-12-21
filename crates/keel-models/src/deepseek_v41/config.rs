use super::{
    DeepseekV41Planner, VisionConfig, VisionConfigError,
    constraint::OutputControl,
    tokens::{TokenizerFile, Tokens},
};
use keel_tokenize::Tokenizer;
use serde::Deserialize;
use std::{fs, path::Path};

// ---------------------------------------------------------------------------
// Checkpoint Loading Configuration
// ---------------------------------------------------------------------------

#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error("cannot open checkpoint file {file}: {source}")]
    Io {
        file: &'static str,
        source: std::io::Error,
    },
    #[error("cannot parse checkpoint file {file}: {source}")]
    Json {
        file: &'static str,
        source: serde_json::Error,
    },
    #[error("invalid DeepSeek V4.1 configuration: {0}")]
    Invalid(&'static str),
    #[error("missing added token {0}")]
    MissingToken(&'static str),
    #[error(transparent)]
    Literals(#[from] aho_corasick::BuildError),
    #[error(transparent)]
    Vision(#[from] VisionConfigError),
    #[error(transparent)]
    Tokenizer(#[from] keel_tokenize::Error),
}

#[derive(Deserialize)]
struct Checkpoint {
    model_type: String,
    bos_token_id: u32,
    eos_token_id: u32,
    image_token_id: u32,
    text_config: TextConfig,
    vision_config: VisionConfig,
}

#[derive(Deserialize)]
struct TextConfig {
    max_position_embeddings: u32,
    vocab_size: u32,
}

pub(super) struct Config {
    pub context_length: u32,
    pub planner: DeepseekV41Planner,
    pub tokens: Tokens,
    pub control: OutputControl,
    pub tokenization: crate::custom::tokenize::ByteLevel,
}

impl Config {
    pub fn load(path: &Path) -> Result<Self, LoadError> {
        let checkpoint: Checkpoint = crate::custom::checkpoint::read_json(path, "config.json")?;
        if checkpoint.model_type != "deepseek_v41"
            || checkpoint.text_config.max_position_embeddings == 0
        {
            return Err(LoadError::Invalid(
                "expected a DeepSeek V4.1 checkpoint with a positive context length",
            ));
        }
        let file = "tokenizer.json";
        let json =
            fs::read_to_string(path.join(file)).map_err(|source| LoadError::Io { file, source })?;
        let tokenizer: TokenizerFile =
            serde_json::from_str(&json).map_err(|source| LoadError::Json { file, source })?;
        let tokens = Tokens::load(&tokenizer.added_tokens)?;
        let ids = tokens.controls;
        if (ids.bos, ids.eos, ids.image)
            != (
                checkpoint.bos_token_id,
                checkpoint.eos_token_id,
                checkpoint.image_token_id,
            )
        {
            return Err(LoadError::Invalid(
                "config.json and tokenizer.json disagree on BOS, EOS or image token id",
            ));
        }
        let control = OutputControl::new(tokenizer, ids, checkpoint.text_config.vocab_size)?;
        Ok(Self {
            context_length: checkpoint.text_config.max_position_embeddings,
            planner: DeepseekV41Planner::new(checkpoint.vision_config)?,
            tokens,
            control,
            tokenization: crate::custom::tokenize::ByteLevel::new(
                Tokenizer::from_json_with_splits(
                    &json,
                    &[&crate::custom::tokenize::DEEPSEEK_SPLITS],
                )?,
                [
                    ids.bos,
                    ids.eos,
                    ids.thinking_start,
                    ids.thinking_end,
                    ids.dsml,
                ],
            )
            .with_media_token(ids.image),
        })
    }
}

impl From<crate::custom::checkpoint::ReadError> for LoadError {
    fn from(err: crate::custom::checkpoint::ReadError) -> Self {
        use crate::custom::checkpoint::ReadError;
        match err {
            ReadError::Io { file, source } => Self::Io { file, source },
            ReadError::Json { file, source } => Self::Json { file, source },
        }
    }
}

use super::Deployment;
pub use super::deployment::{
    DEEPSEEK_V41_FLASH_FRONTIER_GROUP_BYTES_PER_RANK, deepseek_v41_flash_frontier_group_bytes,
};
use crate::custom::config as shared;
pub use shared::{
    AffinityMode, AssignedPreprocessExtra as DeepSeekV41AssignedPreprocessExtra, ByteSize,
    ChunkCacheConfig, CpuAffinityConfig, CpuAffinityOverrides, GatewayClusterConfig,
    KvMigrationToml, MasterClusterConfig, MasterGatewayConfig, MasterRouterConfig,
    NodeIdentityConfig, NodeStorageConfig, VisionBatchConfig, format_cache_tier,
    format_migration_target_policy, parse_cache_tier, parse_migration_target_policy,
    parse_required_cache_tier, parse_storage_scope,
};
pub type ModelConfig = shared::ModelConfig<Deployment>;
pub type RoleTemplateConfig = shared::RoleTemplateConfig<Deployment>;
pub type RolesConfig = shared::RolesConfig<Deployment>;
pub type MasterConfig = shared::MasterConfig<Deployment>;
pub type NodeHardwareConfig = shared::NodeHardwareConfig<Deployment>;
pub type NodeConfig = shared::NodeConfig<Deployment>;
pub type GatewayConfig = shared::GatewayConfig<Deployment>;
pub type DeepSeekV41AssignedModelConfig = shared::AssignedModelConfig<Deployment>;
pub type DeepSeekV41AssignedReplicaExtra = shared::AssignedReplicaExtra<Deployment>;
pub type DeepSeekV41NodeAssigner = shared::TemplateAssigner<Deployment>;
#[cfg(test)]
mod tests {
    use std::time::Instant;

    use keel_router::{IncarnationId, NodeId};

    use super::*;
    use keel_router::{
        CacheTier, ClusterState, GpuInfo, HardwareInventory, MigrationTargetPolicy, NodeAssigner,
        NodeLifecycle, NodeState, ReplicaRole, StorageScope, StorageVolumeSpec, TierId,
    };
    use std::collections::BTreeMap;

    #[test]
    fn byte_size_parses_integers_and_human_units() {
        assert_eq!(ByteSize::parse("0").unwrap().as_u64(), 0);
        assert_eq!(ByteSize::parse("4096").unwrap().as_u64(), 4096);
        assert_eq!(ByteSize::parse("16KiB").unwrap().as_u64(), 16 << 10);
        assert_eq!(ByteSize::parse("256MiB").unwrap().as_u64(), 256 << 20);
        assert_eq!(ByteSize::parse("512M").unwrap().as_u64(), 512 << 20);
        assert_eq!(ByteSize::parse("64GiB").unwrap().as_u64(), 64 << 30);
        assert_eq!(ByteSize::parse("128G").unwrap().as_u64(), 128 << 30);
        assert_eq!(ByteSize::parse("2TiB").unwrap().as_u64(), 2 << 40);
        assert!(ByteSize::parse("-1").is_err());
        assert!(ByteSize::parse("12XB").is_err());
        assert!(ByteSize::parse("").is_err());
    }

    #[test]
    fn cache_tier_and_migration_policy_parsers() {
        assert_eq!(parse_cache_tier("none").unwrap(), None);
        assert_eq!(
            parse_cache_tier("gpu").unwrap(),
            Some(CacheTier::GpuWorkspace)
        );
        assert_eq!(
            parse_cache_tier("host_local").unwrap(),
            Some(CacheTier::HostLocal)
        );
        assert_eq!(
            parse_cache_tier("host_pool").unwrap(),
            Some(CacheTier::HostPool)
        );
        assert_eq!(
            parse_cache_tier("storage:0").unwrap(),
            Some(CacheTier::Storage { priority: 0 })
        );
        assert_eq!(
            parse_cache_tier("storage:3").unwrap(),
            Some(CacheTier::Storage { priority: 3 })
        );
        assert!(parse_cache_tier("unknown").is_err());

        assert_eq!(
            parse_migration_target_policy("auto_fallback").unwrap(),
            MigrationTargetPolicy::AutoFallback
        );
        assert_eq!(
            parse_migration_target_policy("explicit:host_pool").unwrap(),
            MigrationTargetPolicy::ExplicitTier(CacheTier::HostPool)
        );
        assert_eq!(
            parse_migration_target_policy("explicit_tier:storage:1").unwrap(),
            MigrationTargetPolicy::ExplicitTier(CacheTier::Storage { priority: 1 })
        );
        assert!(parse_migration_target_policy("explicit:none").is_err());
    }

    #[test]
    fn admission_tiers_match_groups_and_worker_stash_capacity() {
        let source = r#"
[gateway]
default_tier = "fast"
[gateway.admission.http]
max_requests = 10
[gateway.admission.http.tiers.fast]
reserve_requests = 2
[gateway.admission.preprocess]
max_bytes = 6000
[gateway.admission.preprocess.tiers.fast]
reserve_bytes = 1024
[gateway.admission.media]
max_pixels = 3000
[gateway.admission.media.tiers.fast]
reserve_bytes = 512
reserve_pixels = 2000
[roles.prefill]
with_preprocess = true
stash_bytes = 1024
[[router.qos.groups]]
tier = "fast"
"#;
        let cfg = MasterConfig::from_toml_str(source).unwrap();
        assert_eq!(cfg.gateway.admission.http.max_requests, Some(10));
        assert!(MasterConfig::from_toml_str(&source.replace("tiers.fast", "tiers.typo")).is_err());
        assert!(
            MasterConfig::from_toml_str(&source.replace("stash_bytes = 1024", "stash_bytes = 256"))
                .is_err()
        );
    }

    #[test]
    fn master_config_toml_parse_and_roundtrip() {
        let toml_text = r#"
[cluster]
proc_name = "keel-master"
link_listen = "tcp:0.0.0.0:19100"
admin_bind = "127.0.0.1:19180"
enable_rdma = true
rdma_nics = ["nic0", "nic1"]
worker_threads = 8
drain_timeout_secs = 120

[gateway]
enabled = true
bind = "0.0.0.0:8088"
gateway_id = 3
with_preprocess = true
chunk_cache_bytes = "512MiB"
stash_bytes = 67108864
default_tier = "fast"

[model]
model_id = "deepseek-flash"
page_tokens = 64
engram_staging_bytes = "512MiB"
mock = true

[router]
min_gather_tokens = 256
handoff_select_lead_steps = 2
handoff_transfer_lead_steps = 1

[router.prefill]
cost_exponent = 0.5
planning_horizon_steps = 4
min_chunk_tokens = 512

[management.migration]
default_max_tier = "storage:0"
target_policy = { explicit_tier = "host_pool" }
skip_shared_storage = false
max_in_flight_batches = 8
max_slots_per_batch = 128

[roles.prefill]
parallelism = { tp = 4 }
replicas_per_node = 2
max_seqs = 32
handoff_slots = 32
host_local_bytes = "64GiB"
handoff_staging_slots = 16
with_preprocess = true

[roles.decode]
parallelism = { tp = 4 }
replicas_per_node = 2
tier = "fast"
enable_cuda_graph = true
host_pool_bytes = "128G"

[roles.nodes.special-node]
role = "both"
parallelism = { tp = 2 }
replicas_per_node = 1
tier = "fast"
"#;
        let parsed = MasterConfig::from_toml_str(toml_text).expect("parse master.toml");
        assert_eq!(parsed.cluster.proc_name, "keel-master");
        assert_eq!(parsed.gateway.chunk_cache_bytes, ByteSize(512 << 20));
        assert_eq!(parsed.gateway.stash_bytes, ByteSize(64 << 20));
        assert_eq!(
            parsed.model.backend.engram_staging_bytes,
            Some(ByteSize(512 << 20))
        );
        assert_eq!(
            parsed.management.migration.default_max_tier,
            Some(CacheTier::Storage { priority: 0 })
        );
        assert_eq!(
            parsed.management.migration.target_policy,
            MigrationTargetPolicy::ExplicitTier(CacheTier::HostPool)
        );
        assert!(!parsed.management.migration.skip_shared_storage);
        assert_eq!(
            parsed.roles.prefill.as_ref().unwrap().host_local_bytes,
            Some(ByteSize(64 << 30))
        );
        assert_eq!(
            parsed.roles.decode.as_ref().unwrap().host_pool_bytes,
            Some(ByteSize(128 << 30))
        );
        assert!(parsed.roles.nodes.contains_key("special-node"));

        let serialized = toml::to_string(&parsed).expect("serialize master.toml");
        let reparsed = MasterConfig::from_toml_str(&serialized).expect("roundtrip master.toml");
        assert_eq!(parsed, reparsed);
    }

    #[test]
    fn node_and_gateway_config_toml_roundtrip() {
        let node_toml = r#"
[node]
name = "gpu-node-01"
master = "master@tcp:192.0.2.1:19000"
role_hint = "prefill"
worker_threads = 16
heartbeat_interval_ms = 500

[node.labels]
zone = "rack-a"
role = "prefill"

[hardware]
cuda_devices = ["0", "1", "2", "3", "4", "5", "6", "7"]
enable_rdma = true
rdma_nics = ["nic0"]
host_kv_budget = "256GiB"

[[hardware.storage]]
path = "/srv/cache/local/kv"
priority = 0
scope = "local"
max_bytes = "1TiB"

[[hardware.storage]]
path = "/srv/cache/shared/kv"
priority = 1
scope = "shared"
max_bytes = "4TiB"
"#;
        let node = NodeConfig::from_toml_str(node_toml).expect("parse node.toml");
        assert_eq!(node.node.name, "gpu-node-01");
        assert_eq!(node.hardware.cuda_devices.len(), 8);
        assert_eq!(node.hardware.host_kv_budget, ByteSize(256 << 30));
        let inv = node.build_inventory().expect("build inventory");
        assert_eq!(inv.gpus.len(), 8);
        assert_eq!(inv.storage_volumes.len(), 2);
        assert_eq!(inv.storage_volumes[0].scope, StorageScope::Local);
        assert_eq!(inv.storage_volumes[1].scope, StorageScope::Shared);

        let serialized = toml::to_string(&node).expect("serialize node.toml");
        let reparsed = NodeConfig::from_toml_str(&serialized).expect("roundtrip node.toml");
        assert_eq!(node, reparsed);

        let gw_toml = r#"
[cluster]
proc_name = "gw-edge-1"
master = "master@tcp:192.0.2.1:19000"

[gateway]
bind = "0.0.0.0:8080"
gateway_id = 4
with_preprocess = false

[model]
model_id = "deepseek-flash"
mock = true
"#;
        let gw = GatewayConfig::from_toml_str(gw_toml).expect("parse gateway.toml");
        assert_eq!(gw.cluster.proc_name, "gw-edge-1");
        assert!(!gw.gateway.with_preprocess);
        let gw_ser = toml::to_string(&gw).expect("serialize gateway.toml");
        let gw_re = GatewayConfig::from_toml_str(&gw_ser).expect("roundtrip gateway.toml");
        assert_eq!(gw, gw_re);
    }

    fn make_test_node(
        id: u32,
        name: &str,
        role_hint: Option<&str>,
        label_role: Option<&str>,
        gpus: &[&str],
    ) -> NodeState {
        let mut labels = BTreeMap::new();
        if let Some(r) = label_role {
            labels.insert("role".into(), r.into());
        }
        NodeState {
            id: NodeId(id),
            name: name.into(),
            proc_name: name.into(),
            control_addr: None,
            peer: None,
            control_ep: "node".into(),
            link_addr: None,
            transport_peer_addr: format!("loopback:{name}"),
            host_mem_bytes: 0,
            last_heartbeat: Instant::now(),
            replica_ids: Vec::new(),
            host_pool_ids: Vec::new(),
            region_ids: Vec::new(),
            healthy: false,
            incarnation: IncarnationId(1),
            lifecycle: NodeLifecycle::Stopped,
            labels,
            role_hint: role_hint.map(ToOwned::to_owned),
            inventory: Some(HardwareInventory {
                gpus: gpus
                    .iter()
                    .enumerate()
                    .map(|(i, dev)| GpuInfo {
                        ordinal: i as u32,
                        device_id: (*dev).into(),
                        name: String::new(),
                        vram_bytes: 0,
                    })
                    .collect(),
                storage_volumes: vec![StorageVolumeSpec {
                    path: "/tmp/kv0".into(),
                    priority: 0,
                    scope: StorageScope::Local,
                    max_bytes: 1 << 30,
                }],
                has_preprocess_cap: true,
                ..HardwareInventory::default()
            }),
            assignment: None,
            assignment_generation: 0,
        }
    }

    #[test]
    fn mixed_groups_inherit_segmented_kv_for_both_initial_roles() {
        use crate::deepseek_v41::serving::DeepSeekV41VllmSlaveConfig;

        let master = MasterConfig::from_toml_str(
            r#"
            [roles.prefill]
            available_kv_bytes = "27136MiB"
            [roles.decode]
            available_kv_bytes = "44GiB"
            [[roles.groups]]
            name = "bench-p0"
            members = [{node="mixed", devices=["0","1","2","3"]}]
            [roles.groups.template]
            role = "prefill"
            parallelism = {tp=4}
            elastic_pd = true
            available_kv_bytes = "27136MiB"
            [[roles.groups]]
            name = "bench-d0"
            members = [{node="mixed", devices=["4","5","6","7"]}]
            [roles.groups.template]
            role = "decode"
            parallelism = {tp=4}
            elastic_pd = true
            available_kv_bytes = "44GiB"
            "#,
        )
        .unwrap();
        let mut cluster = ClusterState::new();
        let node = make_test_node(
            1,
            "mixed",
            None,
            None,
            &["0", "1", "2", "3", "4", "5", "6", "7"],
        );
        cluster.insert_node(node.clone());
        let assignment = DeepSeekV41NodeAssigner::from_master_config(&master)
            .plan_node_assignment(&node, &cluster)
            .unwrap();
        let [p, d] = assignment.replicas.as_slice() else {
            panic!("expected one colocated pair");
        };
        assert_eq!(
            (p.role, d.role),
            (ReplicaRole::Prefill, ReplicaRole::Decode)
        );
        for rep in [p, d] {
            let extra: DeepSeekV41AssignedReplicaExtra =
                serde_json::from_str(&rep.extra_config_json).unwrap();
            assert!(extra.backend.elastic_pd);
            assert_eq!(extra.prefill_available_kv_bytes, Some(27136 << 20));
            assert_eq!(extra.decode_available_kv_bytes, Some(44 << 30));
            let mut cfg = DeepSeekV41VllmSlaveConfig {
                elastic_pd: extra.backend.elastic_pd,
                ..Default::default()
            };
            cfg.launch.role = rep.role;
            cfg.launch.available_kv_bytes = extra.available_kv_bytes;
            cfg.launch.prefill_available_kv_bytes = extra.prefill_available_kv_bytes;
            cfg.launch.decode_available_kv_bytes = extra.decode_available_kv_bytes;
            cfg.apply_elastic_envelope();
            assert!(cfg.profile_settings().is_some());
            let spec = cfg.pool_spec();
            assert_eq!(spec.prefill_available_kv_bytes, Some(27136 << 20));
            assert_eq!(spec.decode_available_kv_bytes, Some(44 << 30));

            // The launching node can opt in independently of the master.
            cfg.elastic_pd = false;
            cfg.apply_elastic_envelope();
            let enabled = std::env::var("KEEL_DEEPSEEK_V41_ELASTIC_PD").as_deref() == Ok("1");
            assert_eq!(cfg.profile_settings().is_some(), enabled);
            let spec = cfg.pool_spec();
            assert_eq!(
                spec.prefill_available_kv_bytes,
                enabled.then_some(27136 << 20)
            );
            assert_eq!(spec.decode_available_kv_bytes, enabled.then_some(44 << 30));
        }
    }

    #[test]
    fn deployment_options_cross_only_their_intended_boundaries() {
        let master = MasterConfig::from_toml_str(
            r#"
[model]
engram_staging_bytes = "512MiB"
[roles.hybrid]
enable_cuda_graph = true
prefill_bf16_attn_proj = true
"#,
        )
        .unwrap();
        let mut assigner = DeepSeekV41NodeAssigner::from_master_config(&master);
        let assignment = assigner
            .plan_node_assignment(
                &make_test_node(1, "h", Some("hybrid"), None, &["0"]),
                &ClusterState::new(),
            )
            .unwrap();
        let model: serde_json::Value = serde_json::from_str(&assignment.model_config_json).unwrap();
        assert_eq!(model["engram_staging_bytes"], 512u64 << 20);
        let rep: serde_json::Value =
            serde_json::from_str(&assignment.replicas[0].extra_config_json).unwrap();
        assert_eq!(rep["enable_cuda_graph"], true);
        assert_eq!(rep["prefill_bf16_attn_proj"], true);
        let decoded: DeepSeekV41AssignedReplicaExtra = serde_json::from_value(rep).unwrap();
        assert_eq!(decoded.backend, master.roles.hybrid.unwrap().backend);
        let node = NodeConfig::from_toml_str(
            "[hardware]\nengram_uds='/run/engram.sock'\npython_bin='/opt/python'",
        )
        .unwrap();
        assert_eq!(
            node.build_inventory()
                .unwrap()
                .extensions
                .get("deepseek_v41.engram_uds")
                .map(String::as_str),
            Some("/run/engram.sock")
        );
        assert_eq!(node.hardware.backend.python_bin, Path::new("/opt/python"));
    }

    #[test]
    fn hybrid_owns_exactly_one_disjoint_tp_group_per_replica() {
        let mut cfg = MasterConfig::default();
        cfg.roles.hybrid = Some(RoleTemplateConfig {
            parallelism: keel_router::Parallelism {
                tp: 2,
                ..Default::default()
            },
            replicas_per_node: 2,
            tier: "fast".to_owned(),
            ..RoleTemplateConfig::default()
        });
        let mut assigner = DeepSeekV41NodeAssigner::from_master_config(&cfg);
        let cluster = ClusterState::new();
        let mut plan = |devices: &[&str]| {
            let node = make_test_node(1, "hybrid", Some("hybrid"), None, devices);
            assigner.plan_node_assignment(&node, &cluster)
        };
        assert!(plan(&["0", "1", "2"]).is_none());
        assert!(plan(&["0", "1", "2", "0"]).is_none());
        let assignment = plan(&["0", "1", "2", "3"]).unwrap();
        assert_eq!(assignment.replicas.len(), 2);
        assert!(
            assignment
                .replicas
                .iter()
                .all(|r| r.role == ReplicaRole::Hybrid)
        );
        assert_eq!(
            assignment.replicas[0]
                .execution
                .local_plan()
                .unwrap()
                .devices,
            ["0", "1"]
        );
        assert_eq!(
            assignment.replicas[1]
                .execution
                .local_plan()
                .unwrap()
                .devices,
            ["2", "3"]
        );
        assert_eq!(assignment.replicas[0].tier, Some(TierId::new("fast")));
    }

    #[test]
    fn node_assigner_priority_gpu_slicing_and_auto_balance() {
        let mut master = MasterConfig::default();
        master.model.model_id = "deepseek-v41-test".into();
        master.roles.prefill = Some(RoleTemplateConfig {
            parallelism: keel_router::Parallelism {
                tp: 4,
                ..Default::default()
            },
            replicas_per_node: 2,
            with_preprocess: true,
            host_local_slots: 64,
            attach_storages: true,
            ..RoleTemplateConfig::default()
        });
        master.roles.decode = Some(RoleTemplateConfig {
            parallelism: keel_router::Parallelism {
                tp: 4,
                ..Default::default()
            },
            replicas_per_node: 2,
            tier: "fast".into(),
            attach_storages: false,
            ..RoleTemplateConfig::default()
        });
        master.roles.nodes.insert(
            "override-node".into(),
            RoleTemplateConfig {
                role: Some("both".into()),
                parallelism: keel_router::Parallelism {
                    tp: 2,
                    ..Default::default()
                },
                replicas_per_node: 1,
                tier: "special".into(),
                ..RoleTemplateConfig::default()
            },
        );

        let mut assigner = DeepSeekV41NodeAssigner::from_master_config(&master);
        let mut cluster = ClusterState::new();

        // 1. Exact node-name override wins over role_hint="prefill".
        let n_override = make_test_node(
            1,
            "override-node",
            Some("prefill"),
            None,
            &["0", "1", "2", "3"],
        );
        let a_override = assigner
            .plan_node_assignment(&n_override, &cluster)
            .expect("override assignment");
        assert_eq!(a_override.replicas.len(), 2);
        assert_eq!(a_override.replicas[0].role, ReplicaRole::Prefill);
        assert_eq!(
            a_override.replicas[0]
                .execution
                .local_plan()
                .unwrap()
                .devices,
            vec!["0", "1"]
        );
        assert_eq!(a_override.replicas[1].role, ReplicaRole::Decode);
        assert_eq!(a_override.replicas[1].tier, Some(TierId::new("special")));
        assert_eq!(
            a_override.replicas[1]
                .execution
                .local_plan()
                .unwrap()
                .devices,
            vec!["2", "3"]
        );

        // 2. Role hint "prefill" slices 8 GPUs into two TP=4 replicas + attaches storages + preprocess.
        let n_p = make_test_node(
            2,
            "node-p",
            Some("prefill"),
            Some("decode"),
            &["0", "1", "2", "3", "4", "5", "6", "7"],
        );
        let a_p = assigner
            .plan_node_assignment(&n_p, &cluster)
            .expect("prefill assignment");
        assert_eq!(a_p.replicas.len(), 2);
        assert_eq!(
            a_p.replicas[0].execution.local_plan().unwrap().devices,
            vec!["0", "1", "2", "3"]
        );
        assert_eq!(
            a_p.replicas[1].execution.local_plan().unwrap().devices,
            vec!["4", "5", "6", "7"]
        );
        assert_eq!(a_p.storages.len(), 1);
        assert!(a_p.preprocess.is_some());

        // 3. Auto-balance: with empty cluster, first auto node gets Decode, second gets Prefill.
        let mut n_auto1 = make_test_node(
            3,
            "auto-1",
            Some("auto"),
            None,
            &["0", "1", "2", "3", "4", "5", "6", "7"],
        );
        let a_auto1 = assigner
            .plan_node_assignment(&n_auto1, &cluster)
            .expect("auto1 assignment");
        assert_eq!(a_auto1.replicas[0].role, ReplicaRole::Decode);
        assert!(a_auto1.storages.is_empty());
        n_auto1.lifecycle = NodeLifecycle::Starting;
        n_auto1.assignment = Some(a_auto1);
        cluster.insert_node(n_auto1);

        let n_auto2 = make_test_node(
            4,
            "auto-2",
            None,
            None,
            &["0", "1", "2", "3", "4", "5", "6", "7"],
        );
        let a_auto2 = assigner
            .plan_node_assignment(&n_auto2, &cluster)
            .expect("auto2 assignment");
        assert_eq!(a_auto2.replicas[0].role, ReplicaRole::Prefill);
    }

    #[test]
    fn affinity_toml_section_roundtrips_and_validates_overrides() {
        let master_toml = r#"
[affinity]
mode = "auto"
replica_cpus_per_rank = 4
node_cpus = 16
master_cpus = 48
auxiliary_cpus = 16
preprocess_cpus = 64
os_reserve_cpus = 16
pin_gpu_numa = true
smt_pair_aware = true
colocated_node = true
colocated_gpus = 8

[affinity.overrides]
auxiliary = "rel:0-15"
"#;
        let parsed = MasterConfig::from_toml_str(master_toml).unwrap();
        assert_eq!(parsed.affinity.mode, AffinityMode::Auto);
        assert!(parsed.affinity.colocated_node);
        assert_eq!(parsed.affinity.colocated_gpus, 8);
        assert_eq!(
            parsed.affinity.overrides.auxiliary.as_deref(),
            Some("rel:0-15")
        );
        let ser = toml::to_string(&parsed).unwrap();
        let re = MasterConfig::from_toml_str(&ser).unwrap();
        assert_eq!(parsed, re);

        let node_toml = r#"
[node]
name = "worker-01"

[affinity]
mode = "off"
colocated_master = true
preprocess_cpus = 16

[affinity.overrides.replicas]
d0 = "7-14,103-110"
"#;
        let node = NodeConfig::from_toml_str(node_toml).unwrap();
        assert_eq!(node.affinity.mode, AffinityMode::Off);
        assert!(node.affinity.colocated_master);
        assert_eq!(node.affinity.preprocess_cpus, 16);
        assert_eq!(
            node.affinity
                .overrides
                .replicas
                .get("d0")
                .map(String::as_str),
            Some("7-14,103-110")
        );
        let nser = toml::to_string(&node).unwrap();
        let nre = NodeConfig::from_toml_str(&nser).unwrap();
        assert_eq!(node, nre);

        // Invalid override syntax must fail config validation.
        let bad = r#"
[affinity.overrides]
node = "20-10"
"#;
        assert!(NodeConfig::from_toml_str(bad).is_err());
        assert!(MasterConfig::from_toml_str(bad).is_err());
    }

    #[test]
    fn example_toml_templates_parse_and_validate() {
        let m_ded = MasterConfig::from_toml_str(include_str!(
            "../../tests/fixtures/examples/master-dedicated.toml"
        ))
        .expect("parse master-dedicated.toml");
        assert_eq!(m_ded.model.idle_gpu_utilization, Some(0.5));
        assert_eq!(m_ded.affinity.mode, AffinityMode::Auto);
        assert!(!m_ded.affinity.colocated_node);
        let prefill = m_ded.roles.prefill.as_ref().unwrap();
        assert_eq!((prefill.parallelism.tp, prefill.replicas_per_node), (2, 1));
        assert!(prefill.enable_vision);
        assert_eq!(prefill.max_seqs, 16);
        assert_eq!(prefill.max_batch_tokens, 4096);
        assert!(prefill.with_preprocess);
        let decode = m_ded.roles.decode.as_ref().unwrap();
        assert_eq!((decode.parallelism.tp, decode.replicas_per_node), (2, 1));
        assert_eq!(decode.max_seqs, 32);
        assert_eq!(decode.max_batch_tokens, 1024);
        assert!(decode.backend.enable_cuda_graph);
        assert!(decode.with_preprocess);
        assert_eq!(decode.adaptive_spec_widths, vec![(16, 4), (32, 3)]);

        let m_col = MasterConfig::from_toml_str(include_str!(
            "../../tests/fixtures/examples/master-colocated.toml"
        ))
        .expect("parse master-colocated.toml");
        assert!(m_col.affinity.colocated_node);
        assert_eq!(m_col.affinity.master_cpus, 8);
        assert_eq!(m_col.affinity.preprocess_cpus, 4);

        let n_pre = NodeConfig::from_toml_str(include_str!(
            "../../tests/fixtures/examples/node-prefill.toml"
        ))
        .expect("parse node-prefill.toml");
        assert_eq!(n_pre.hardware.cuda_devices.len(), 2);
        assert_eq!(n_pre.hardware.host_kv_budget, ByteSize(64 << 30));
        assert_eq!(n_pre.affinity.mode, AffinityMode::Auto);

        let n_dec = NodeConfig::from_toml_str(include_str!(
            "../../tests/fixtures/examples/node-decode.toml"
        ))
        .expect("parse node-decode.toml");
        assert_eq!(n_dec.hardware.cuda_devices.len(), 2);
        assert_eq!(n_dec.hardware.host_kv_budget, ByteSize(64 << 30));
        assert_eq!(n_dec.affinity.mode, AffinityMode::Auto);
    }

    #[test]
    fn prefill_handoff_slots_below_max_seqs_rejected_early() {
        for field in ["max_seqs", "max_batch_tokens"] {
            let raw = format!("[roles.prefill]\n{field} = 0\nhandoff_slots = 16");
            assert!(MasterConfig::from_toml_str(&raw).is_err());
        }
        let bad_prefill = r#"
[roles.prefill]
parallelism = { tp = 4 }
max_seqs = 64
handoff_slots = 32
"#;
        let err = MasterConfig::from_toml_str(bad_prefill).unwrap_err();
        assert!(
            err.contains("handoff_slots (32) must be >= max_seqs (64)"),
            "{err}"
        );

        let ok_prefill_and_decode = r#"
[roles.prefill]
parallelism = { tp = 4 }
max_seqs = 64
handoff_slots = 64

[roles.decode]
parallelism = { tp = 4 }
max_seqs = 512
handoff_slots = 256
"#;
        MasterConfig::from_toml_str(ok_prefill_and_decode).expect("valid handoff_slots");

        let bad_node_override = r#"
[roles.nodes.node-master]
role = "prefill"
parallelism = { tp = 4 }
max_seqs = 256
handoff_slots = 64
"#;
        assert!(MasterConfig::from_toml_str(bad_node_override).is_err());

        let bad_hybrid_frontier = r#"
[roles.hybrid]
parallelism = { tp = 4 }
max_seqs = 64
handoff_slots = 32
host_local_frontier_bytes = "256MiB"
"#;
        assert!(MasterConfig::from_toml_str(bad_hybrid_frontier).is_err());
    }

    #[test]
    fn idle_gpu_utilization_validates_bounds_and_roundtrips() {
        let ok = r#"
[model]
idle_gpu_utilization = 0.95

[roles.prefill]
parallelism = { tp = 4 }
max_seqs = 16
handoff_slots = 16

[roles.decode]
parallelism = { tp = 4 }
idle_gpu_utilization = 0.0
"#;
        let parsed = MasterConfig::from_toml_str(ok).expect("valid idle_gpu_utilization");
        assert_eq!(parsed.model.idle_gpu_utilization, Some(0.95));
        assert_eq!(
            parsed.roles.prefill.as_ref().unwrap().idle_gpu_utilization,
            None
        );
        assert_eq!(
            parsed.roles.decode.as_ref().unwrap().idle_gpu_utilization,
            Some(0.0)
        );
        let ser = toml::to_string(&parsed).unwrap();
        let reparsed = MasterConfig::from_toml_str(&ser).unwrap();
        assert_eq!(parsed, reparsed);

        for bad in [
            "[model]\nidle_gpu_utilization = -0.1\n",
            "[model]\nidle_gpu_utilization = 1.05\n",
            "[roles.decode]\nidle_gpu_utilization = 1.5\n",
        ] {
            assert!(MasterConfig::from_toml_str(bad).is_err(), "{bad}");
        }
        for raw in ["1.000000001", "-1e-50", "nan", "inf"] {
            let model = format!("[model]\nidle_gpu_utilization = {raw}\n");
            assert!(MasterConfig::from_toml_str(&model).is_err());
            assert!(GatewayConfig::from_toml_str(&model).is_err());
            let node = format!("[hardware]\nidle_gpu_utilization = {raw}\n");
            assert!(NodeConfig::from_toml_str(&node).is_err());
        }
        assert!(NodeConfig::from_toml_str("[hardware]\nidle_gpu_utilization = 0.95\n").is_ok());
        assert!(NodeConfig::from_toml_str("[hardware]\nidle_gpu_utilization = -0.5\n").is_err());
        assert!(NodeConfig::from_toml_str("[hardware]\nidle_gpu_utilization = 1.1\n").is_err());
    }
}
