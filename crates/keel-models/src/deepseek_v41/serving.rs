//! Bundled model full serving assembly: Decode output factory, HTTP Gateway handler,
//! and Python `vllm.keel` slave launcher for `keel-node::NodeMaster`.

use crate::custom::vllm::LaunchConfig;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;

use keel_engine::{
    EngineSession, KvPoolError, KvPoolSpec, Layouts, LocalCache, ReplicaConfig, ReplicaError,
    RestartMode,
};
use keel_engine_protocol::{ExecutionSpec, OpenError, SpawnConfig, SpeculationSupport};
pub use keel_media::{
    FetchError, FetchLimits, FetchOptions, Fetcher, Limits, RejectRemote, Remote,
};
use keel_node::ManagedReplicaSpec;
#[cfg(test)]
use keel_router::ReplicaRole;
use keel_transport::Fabric;

use super::DeepseekV41;
use super::engine::{Components, DeepSeekV41EngineSpec};
use super::engram::{
    EngramCapabilities, EngramHostClient, EngramRowFormat, table::checkpoint_identity,
};

/// Install the physical interpretation of each negotiated engine packing
/// before allocating a workspace or persistent tier in this layout registry.
pub fn register_packings(layouts: &Layouts) -> Result<(), keel_engine::LayoutError> {
    use keel_engine::{KvPacking, PackingBacking};
    layouts.register_packings([
        (
            "nvfp4_b1_planar_288b",
            KvPacking::default().with_planes([256, 32])?,
        ),
        ("mxfp4_68b", KvPacking::default().with_planes([64, 4])?),
        (
            "swa_c2_host_v1",
            KvPacking::new(PackingBacking::HostSnapshot),
        ),
    ])
}

pub(super) fn profile_startup() -> bool {
    std::env::var("KEEL_DEEPSEEK_V41_STARTUP_PROFILE")
        .ok()
        .is_some_and(|v| !matches!(v.trim(), "" | "0" | "false"))
}

/// Suggested draft widths by inclusive candidate count.
pub const DEFAULT_ADAPTIVE_SPEC_WIDTHS: &[(usize, u16)] = &[(64, 4), (256, 3), (384, 2), (512, 1)];

const DEFAULT_ENGRAM_STAGING_BYTES: usize = 64 << 20;

pub type DeepSeekV41OutputFactory = keel_node::RenderOutputFactory<DeepseekV41>;
pub use keel_gateway::handler::{
    GenerationGatewayConfig as DeepSeekV41GatewayConfig,
    GenerationGatewayHandler as DeepSeekV41GatewayHandler, extract_model_hint,
};
pub use keel_preprocess::{
    PreprocessConfig as DeepSeekV41PreprocessConfig,
    build_handler as build_deepseek_v41_preprocess_handler,
};

/// Launch configuration for a Python `vllm.keel` engine slave managed by a
/// [`keel_node::NodeMaster`].
#[derive(Debug, Clone)]
pub struct DeepSeekV41VllmSlaveConfig {
    pub launch: LaunchConfig,
    /// Prepare both execution roles and activate the assigned one before publication.
    pub elastic_pd: bool,
    /// Decode retains a media component only when it can switch to Prefill.
    pub enable_vision: bool,
    pub media_buffer_bytes: usize,
    /// Pre-dequantize attention projections to BF16 for Prefill (`--prefill-bf16-attn-proj`).
    pub prefill_bf16_attn_proj: bool,
    /// Enable Decode CUDA Graph capture in `vllm.keel` (`--enable-cuda-graph`).
    pub enable_cuda_graph: bool,
    pub engram_uds: Option<PathBuf>,
    pub engram_staging_bytes: usize,
    /// Advertise reusable cross-request SWA frontiers (`KEEL_DEEPSEEK_V41_REUSABLE_FRONTIER=1`).
    pub reusable_frontier: bool,
}

impl Default for DeepSeekV41VllmSlaveConfig {
    fn default() -> Self {
        Self {
            launch: LaunchConfig::default(),
            elastic_pd: false,
            enable_vision: false,
            media_buffer_bytes: 16 << 20,
            prefill_bf16_attn_proj: false,
            enable_cuda_graph: false,
            engram_uds: None,
            engram_staging_bytes: DEFAULT_ENGRAM_STAGING_BYTES,
            reusable_frontier: false,
        }
    }
}

/// Errors encountered while launching and assembling a `vllm.keel` replica.
#[derive(Debug, thiserror::Error)]
pub enum DeepSeekV41LaunchError {
    #[error("failed to spawn vllm.keel deepseek_v41 slave: {0}")]
    Spawn(#[from] OpenError),
    #[error("failed to allocate or attach DeepSeek V4.1 KV pool: {0}")]
    KvPool(#[from] KvPoolError),
    #[error("failed to open or configure DeepSeek V4.1 replica: {0}")]
    Replica(#[from] ReplicaError),
    #[error("invalid DeepSeek V4.1 Engram configuration: {0}")]
    EngramConfig(String),
    #[error("failed to connect to shared Engram host server: {0}")]
    EngramConnect(#[from] io::Error),
}

pub type DeepSeekV41NodeReplicaBuilder =
    crate::custom::engine::NodeReplicaBuilder<DeepSeekV41VllmSlaveConfig>;

impl crate::custom::engine::SessionLauncher for DeepSeekV41VllmSlaveConfig {
    type Error = DeepSeekV41LaunchError;
    fn launch_session(
        &self,
        fabric: &Arc<Fabric>,
        layouts: &Arc<Layouts>,
        cache: Option<Arc<LocalCache>>,
    ) -> Result<crate::custom::engine::LaunchedReplica, Self::Error> {
        launch_vllm_deepseek_v41_session(self, fabric, layouts, cache)
    }
}

/// Spawns a Python `vllm.keel` engine slave, allocates and
/// attaches its Master-owned KV pool (`mla_latent`, `index_k`, `swa_state`), opens a
/// [`keel_engine::Replica`], optionally attaches shared Engram Host RAM and Prefill Vision media buffers,
/// and returns a [`ManagedReplicaSpec`] ready for [`keel_node::NodeMaster::new`].
pub fn launch_vllm_deepseek_v41_replica(
    cfg: &DeepSeekV41VllmSlaveConfig,
    fabric: &Arc<Fabric>,
    layouts: &Arc<Layouts>,
) -> Result<ManagedReplicaSpec, DeepSeekV41LaunchError> {
    launch_vllm_deepseek_v41_replica_with_cache(cfg, fabric, layouts, None)
}

/// Same as [`launch_vllm_deepseek_v41_replica`], accepting an optional shared [`LocalCache`] when
/// multiple local replicas or `HostPool`s share the same `Layouts` instance before registration.
pub fn launch_vllm_deepseek_v41_replica_with_cache(
    cfg: &DeepSeekV41VllmSlaveConfig,
    fabric: &Arc<Fabric>,
    layouts: &Arc<Layouts>,
    local_cache: Option<Arc<LocalCache>>,
) -> Result<ManagedReplicaSpec, DeepSeekV41LaunchError> {
    launch_vllm_deepseek_v41_session(cfg, fabric, layouts, local_cache).map(|(spec, _)| spec)
}

fn validate_engram(
    config: &serde_json::Value,
    checkpoint: &std::path::Path,
    caps: Option<&EngramCapabilities>,
) -> Result<(), String> {
    // The slave overlays text_config fields on the outer checkpoint.
    let field = |key: &str| {
        config
            .get("text_config")
            .and_then(|inner| inner.get(key))
            .or_else(|| config.get(key))
    };
    let layers: Vec<u32> = match field("engram_layer_ids") {
        Some(ids) if !ids.is_null() => {
            serde_json::from_value(ids.clone()).map_err(|err| format!("engram_layer_ids: {err}"))?
        }
        _ => Vec::new(),
    };
    if let Some(nested) = field("engram_config").and_then(|c| c.get("layer_ids"))
        && nested.as_array().is_some_and(|ids| !ids.is_empty())
        && nested != &serde_json::json!(layers)
    {
        return Err("engram_config.layer_ids must match the slave's engram_layer_ids".into());
    }
    if layers.is_empty() {
        if caps.is_some() {
            return Err("Engram configured for a checkpoint without Engram layers".into());
        }
        return Ok(());
    }
    let host =
        caps.ok_or_else(|| "checkpoint requires --engram-uds or hardware.engram_uds".to_string())?;
    let source = host.checkpoint_id.ok_or_else(|| {
        "Engram host does not report a real checkpoint (synthetic or unknown source)".to_owned()
    })?;
    let expected = checkpoint_identity(checkpoint)
        .map_err(|e| format!("identify checkpoint {}: {e}", checkpoint.display()))?;
    if source != expected {
        return Err(format!(
            "Engram tables do not match {}",
            checkpoint.display()
        ));
    }
    let size = |key, default| match field(key) {
        None => Ok(default),
        Some(v) => v
            .as_u64()
            .and_then(|n| u16::try_from(n).ok())
            .filter(|&n| n != 0)
            .ok_or_else(|| format!("invalid {key}")),
    };
    let head_dim = size("engram_head_dim", 128)?;
    let max_ngram = size("engram_max_ngram_size", 4)?;
    let heads = size("engram_n_heads", 8)?;
    if host.layer_ids != layers
        || host.head_dim != head_dim
        || host.max_ngram_size != max_ngram
        || host.lookback_depth != max_ngram - 1
        || (max_ngram - 1).checked_mul(heads) != Some(host.n_hash_cols)
        || host.total_table_bytes == 0
    {
        return Err(format!(
            "Engram layout mismatch: expected layers {layers:?}, head_dim={head_dim}, n_heads={heads}, max_ngram_size={max_ngram}, got {host:?}"
        ));
    }
    Ok(())
}

/// Validate the exact connection handed to the component before starting the GPU process.
fn connect_engram(
    cfg: &DeepSeekV41VllmSlaveConfig,
) -> Result<Option<EngramHostClient>, DeepSeekV41LaunchError> {
    let client = cfg
        .engram_uds
        .as_ref()
        .map(EngramHostClient::connect)
        .transpose()?;
    if !cfg.launch.dry_run {
        let checkpoint = cfg.launch.model_path.canonicalize().map_err(|err| {
            DeepSeekV41LaunchError::EngramConfig(format!(
                "{}: {err}",
                cfg.launch.model_path.display()
            ))
        })?;
        let path = checkpoint.join("config.json");
        let raw = std::fs::read(&path).map_err(|err| {
            DeepSeekV41LaunchError::EngramConfig(format!("{}: {err}", path.display()))
        })?;
        let config = serde_json::from_slice(&raw).map_err(|err| {
            DeepSeekV41LaunchError::EngramConfig(format!("{}: {err}", path.display()))
        })?;
        validate_engram(
            &config,
            &checkpoint,
            client.as_ref().map(EngramHostClient::capabilities),
        )
        .map_err(DeepSeekV41LaunchError::EngramConfig)?;
    }
    Ok(client)
}

const VISION_CACHE_BYTES: u64 = 5 << 30;

const HOST_VERIFY_WIDTH: &str = "KEEL_DEEPSEEK_V41_MAX_HOST_VERIFY_TOKENS";
const CAPTURE_WIDTHS: &str = "KEEL_DEEPSEEK_V41_PRECAPTURE_SPEC_WIDTHS";
const ADAPTIVE_SPEC_WIDTHS_ENV: &str = "KEEL_DEEPSEEK_V41_ADAPTIVE_SPEC_WIDTHS";
const CAPTURE_BANNED_COUNT: &str = "KEEL_DEEPSEEK_V41_PRECAPTURE_BANNED_COUNT";
const GRAPH_POLICY: &str = "KEEL_DEEPSEEK_V41_LAUNCH_CG_POLICY";
const STRICT_GRAPHS: &str = "KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG";

fn configure_graph_policy(
    spawn: &mut SpawnConfig,
    policy: Option<&std::ffi::OsStr>,
) -> Result<(), OpenError> {
    // A node supervisor can carry debug settings across many replica lifetimes.
    // Only the managed launch policy opts the serving engine into fatal graph misses.
    let strict = match policy
        .and_then(|p| p.to_str())
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        None if policy.is_none() => "0",
        Some("" | "0" | "false" | "no" | "off") => "0",
        Some("1" | "true" | "yes" | "on") => "1",
        _ => {
            return Err(OpenError::Invalid(format!(
                "{GRAPH_POLICY} must be a boolean"
            )));
        }
    };
    for key in [GRAPH_POLICY, STRICT_GRAPHS] {
        spawn.env.push((key.into(), strict.into()));
    }
    Ok(())
}

const PREFILL_PROFILE: (u32, u32) = (16384, 256);
const DECODE_PROFILE: (u32, u32) = (2048, 512);

impl DeepSeekV41VllmSlaveConfig {
    pub(super) fn profile_settings(&self) -> Option<keel_engine::ProfileSettings> {
        self.elastic_pd.then_some(keel_engine::ProfileSettings {
            prefill: PREFILL_PROFILE,
            decode: DECODE_PROFILE,
            require_decode_graph: self.enable_cuda_graph,
        })
    }

    pub(super) fn apply_elastic_envelope(&mut self) {
        self.elastic_pd |= std::env::var("KEEL_DEEPSEEK_V41_ELASTIC_PD").is_ok_and(|v| v == "1");
        if !self.elastic_pd || self.launch.role == keel_router::ReplicaRole::Hybrid {
            self.elastic_pd = false;
            return;
        }
        // Equal role limits select the fixed allocator and its single launch cap.
        if let Some((base, total)) = self.elastic_budgets()
            && base == total
        {
            self.launch.available_kv_bytes = Some(base);
        }
        self.launch.max_batch_tokens = PREFILL_PROFILE.0;
        self.launch.max_seqs = DECODE_PROFILE.1;
        self.launch.handoff_slots = self.launch.handoff_slots.max(self.launch.max_seqs);
        self.launch.prefill_chunk = PREFILL_PROFILE.0;
        self.enable_vision = true;
        self.enable_cuda_graph = true;
    }

    fn elastic_budgets(&self) -> Option<(u64, u64)> {
        let launch = &self.launch;
        let base = launch
            .prefill_available_kv_bytes
            .or(launch.available_kv_bytes);
        let total = launch
            .decode_available_kv_bytes
            .or(launch.available_kv_bytes);
        base.or(total).zip(total.or(base))
    }

    pub(super) fn pool_spec(&self) -> KvPoolSpec {
        let mut spec = self.launch.pool_spec();
        if self.elastic_pd
            && let Some((base, total)) = self.elastic_budgets()
        {
            spec.prefill_available_kv_bytes = Some(base);
            spec.decode_available_kv_bytes = Some(total);
        }
        spec
    }

    fn vision_enabled(&self) -> bool {
        (self.launch.role.can_prefill() || self.elastic_pd) && self.enable_vision
    }

    /// Builds the supervised `SpawnConfig` for this `vllm.keel` slave.
    /// Shared by initial launch (`spawn_vllm_deepseek_v41_session`) and target-template role restarts.
    pub fn build_spawn_config(
        &self,
        engram_meta_path: Option<&str>,
    ) -> Result<SpawnConfig, OpenError> {
        let vision_enabled = self.vision_enabled();
        if self.elastic_pd
            && let Some((base, total)) = self.elastic_budgets()
            && (base == 0 || base > total)
        {
            return Err(OpenError::Invalid(
                "elastic KV budgets require 0 < Prefill <= Decode".into(),
            ));
        }
        if self.launch.handoff_slots == 0 {
            return Err(OpenError::Invalid("handoff_slots must be positive".into()));
        }
        let mut spawn_cfg = self
            .launch
            .spawn_config("deepseek_v41", self.reusable_frontier)?;
        if self.elastic_pd {
            spawn_cfg
                .env
                .push(("KEEL_DEEPSEEK_V41_ELASTIC_PD".into(), "1".into()));
        } else if self.launch.role == keel_router::ReplicaRole::Hybrid
            && std::env::var_os("KEEL_DEEPSEEK_V41_ELASTIC_PD").is_some()
        {
            spawn_cfg
                .env
                .push(("KEEL_DEEPSEEK_V41_ELASTIC_PD".into(), "0".into()));
        }
        configure_graph_policy(&mut spawn_cfg, std::env::var_os(GRAPH_POLICY).as_deref())?;
        spawn_cfg.client.local_limits.max_context_tokens = 1_048_576;
        spawn_cfg.client.local_limits.max_prompt_tokens = 1_048_576;
        spawn_cfg.client.local_limits.max_active_requests = self.launch.max_seqs.max(64);
        if std::env::var_os("PYTORCH_CUDA_ALLOC_CONF").is_none_or(|s| s.is_empty()) {
            // VMM-backed expandable segments eliminate ~18 GiB/GPU of post-weight-packing
            // PyTorch caching-allocator slab fragmentation before automatic KV pool sizing.
            spawn_cfg.env.push((
                "PYTORCH_CUDA_ALLOC_CONF".into(),
                "expandable_segments:True".into(),
            ));
        }
        if self.reusable_frontier
            && std::env::var_os("KEEL_DEEPSEEK_V41_REUSABLE_FRONTIER").is_none_or(|s| s.is_empty())
        {
            spawn_cfg
                .env
                .push(("KEEL_DEEPSEEK_V41_REUSABLE_FRONTIER".into(), "1".into()));
        }
        if std::env::var_os("KEEL_DEEPSEEK_V41_ENGRAM_META").is_none_or(|s| s.is_empty())
            && let Some(meta_path) = engram_meta_path
            && !meta_path.is_empty()
        {
            spawn_cfg
                .env
                .push(("KEEL_DEEPSEEK_V41_ENGRAM_META".into(), meta_path.to_owned()));
        }
        if vision_enabled {
            spawn_cfg.args.push("--enable-vision".into());
            spawn_cfg.args.push("--config-json".into());
            let mut config = serde_json::json!({"max_vision_cache_bytes": VISION_CACHE_BYTES});
            if self.elastic_pd {
                config["elastic_initial_role"] = if self.launch.role.can_decode() {
                    "consume"
                } else {
                    "produce"
                }
                .into();
                config["prefill_max_rows"] = PREFILL_PROFILE.0.into();
                config["prefill_max_members"] = PREFILL_PROFILE.1.into();
                config["decode_max_rows"] = DECODE_PROFILE.0.into();
                config["decode_max_members"] = DECODE_PROFILE.1.into();
            }
            spawn_cfg.args.push(config.to_string());
        }
        if self.prefill_bf16_attn_proj {
            spawn_cfg.args.push("--prefill-bf16-attn-proj".into());
        }
        self.configure_adaptive_spec_env(
            &mut spawn_cfg,
            std::env::var_os(ADAPTIVE_SPEC_WIDTHS_ENV).as_deref(),
            std::env::var(HOST_VERIFY_WIDTH)
                .ok()
                .and_then(|s| s.trim().parse().ok()),
        );
        self.configure_graphs(
            &mut spawn_cfg,
            std::env::var_os(CAPTURE_WIDTHS).as_deref(),
            std::env::var_os(CAPTURE_BANNED_COUNT).as_deref(),
        );
        Ok(spawn_cfg)
    }

    /// Configures vision embedding reuse on `media` using the checkpoint's hidden size.
    pub fn configure_media_reuse(&self, media: &mut keel_engine::MediaComponent) {
        // The aligner emits BF16 rows plus one newline per grid row and two boundary tokens.
        let path = self.launch.model_path.join("config.json");
        if let Some(hidden) = std::fs::read(path)
            .ok()
            .and_then(|raw| serde_json::from_slice::<serde_json::Value>(&raw).ok())
            .and_then(|c| {
                c.get("text_config")
                    .and_then(|t| t.get("hidden_size"))
                    .or_else(|| c.get("hidden_size"))
                    .and_then(|v| v.as_u64())
            })
            .filter(|h| *h > 0 && *h <= u64::MAX / 2)
        {
            media.enable_token_reuse(VISION_CACHE_BYTES, hidden * 2, |p| {
                u64::from(p.grid_h) * (u64::from(p.grid_w) + 1) + 2
            });
        }
    }

    /// Builds a configured `MediaComponent` when vision is enabled for this role.
    pub fn build_media_component(
        &self,
        vision_policy: keel_engine::VisionBatchPolicy,
    ) -> Option<keel_engine::MediaComponent> {
        if !self.vision_enabled() {
            return None;
        }
        let mut media = keel_engine::MediaComponent::new(
            self.media_buffer_bytes
                .max(super::engine::MIN_MEDIA_BUFFER_BYTES),
        );
        media.set_plan_check(validate_vision_plan);
        media.set_batch_policy(vision_policy);
        self.configure_media_reuse(&mut media);
        Some(media)
    }

    fn configure_adaptive_spec_env(
        &self,
        spawn: &mut SpawnConfig,
        adaptive_env: Option<&std::ffi::OsStr>,
        host_width: Option<u16>,
    ) {
        if self.launch.no_draft || adaptive_env.is_some_and(|s| !s.is_empty()) {
            return;
        }
        if self.launch.adaptive_spec_widths.is_empty() {
            // A single tier preserves the paired neural Verify graph alongside
            // the wider host graph without changing the scheduler's fixed K.
            let width = self.launch.spec_width;
            if self.enable_cuda_graph && width != 0 && host_width.is_some_and(|k| k > 5) {
                spawn.env.push((
                    ADAPTIVE_SPEC_WIDTHS_ENV.into(),
                    format!("{}:{width}", self.launch.max_seqs),
                ));
            }
        } else {
            let formatted = self
                .launch
                .adaptive_spec_widths
                .iter()
                .map(|&(bound, width)| format!("{bound}:{width}"))
                .collect::<Vec<_>>()
                .join(",");
            spawn.env.push((ADAPTIVE_SPEC_WIDTHS_ENV.into(), formatted));
        }
    }

    fn configure_graphs(
        &self,
        spawn: &mut SpawnConfig,
        widths: Option<&std::ffi::OsStr>,
        banned_count_env: Option<&std::ffi::OsStr>,
    ) {
        if !self.enable_cuda_graph {
            return;
        }
        spawn.args.push("--enable-cuda-graph".into());
        // Graph variants depend on K. Export only widths reachable for `1..=self.launch.max_seqs`
        // so unreachable high-batch tiers (e.g. B=384/512 on a max_seqs=128 replica) do not
        // bloat CUDA Graph precapture while keeping 100% CGnew==0 coverage under cancellation.
        if !self.launch.no_draft && widths.is_none_or(|s| s.is_empty()) {
            let mut active_widths: Vec<u16> = if !self.launch.adaptive_spec_widths.is_empty() {
                let mut sorted_tiers = self.launch.adaptive_spec_widths.clone();
                sorted_tiers.sort_unstable_by_key(|&(max_b, _)| max_b);
                let limit_b = usize::try_from(self.launch.max_seqs).unwrap_or(usize::MAX);
                let mut prev_max_b = 0usize;
                let mut reachable = Vec::new();
                for (max_b, w) in sorted_tiers {
                    if prev_max_b >= limit_b && limit_b > 0 {
                        break;
                    }
                    if w > 0 {
                        reachable.push(w);
                    }
                    prev_max_b = prev_max_b.max(max_b);
                }
                reachable
            } else if self.launch.spec_width != 0 {
                vec![self.launch.spec_width]
            } else {
                Vec::new()
            };
            if !active_widths.is_empty() {
                active_widths.sort_unstable_by(|a, b| b.cmp(a));
                active_widths.dedup();
                let csv = active_widths
                    .into_iter()
                    .map(|w| w.to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                spawn.env.push((CAPTURE_WIDTHS.into(), csv));
            }
        }
        // Automatically pass the checkpoint's exact control-token deny-list size so
        // CUDA Graph precapture matches live requests without manual env wiring.
        if banned_count_env.is_none_or(|s| s.is_empty())
            && let Some(count) =
                super::tokens::checkpoint_banned_token_count(&self.launch.model_path)
            && count > 0
        {
            spawn
                .env
                .push((CAPTURE_BANNED_COUNT.into(), count.to_string()));
        }
    }
}

/// Handle for a spawned slave process that has completed `Hello` and `Select`
/// capability discovery and is ready for KV pool binding and component composition.
pub struct SpawnedDeepSeekV41Session {
    cfg: DeepSeekV41VllmSlaveConfig,
    pub(super) client: keel_engine::SessionDriver,
    engram: Option<EngramHostClient>,
    vision_enabled: bool,
    kv_spec: KvPoolSpec,
}

impl SpawnedDeepSeekV41Session {
    pub fn capabilities(&self) -> &keel_engine_protocol::Capabilities {
        self.client.capabilities()
    }

    pub fn shutdown(mut self) {
        let _ = self.client.shutdown(false);
    }
}

fn validate_neural_width(support: &SpeculationSupport) -> Result<(), OpenError> {
    if let SpeculationSupport::SplitDraftVerify { max_width, .. } = support
        && *max_width > 5
    {
        return Err(OpenError::Unsupported(
            "DeepSeek neural draft capacity exceeds five proposals".into(),
        ));
    }
    Ok(())
}

fn validate_vision_plan(plan: &keel_engine_protocol::Plan) -> Result<(), OpenError> {
    let digest = keel_engine_protocol::sha256_hex(
        b"vendor.deepseek_v41.media:aux:encode(keys,slices,RGB8:<IIII:width,height,grid_h,grid_w)|evict(keys)",
    );
    if !plan.aux.input_formats.iter().any(|f| f == "RGB8")
        || !plan.extensions.iter().any(|d| {
            d.namespace == "vendor.deepseek_v41"
                && d.name == "media"
                && d.schema_digest == digest
                && d.scope == keel_engine_protocol::ExtensionScope::Aux
                && d.direction == keel_engine_protocol::ExtensionDirection::NodeToEngine
                && d.required
                && d.max_bytes >= 16
        })
    {
        return Err(OpenError::Unsupported("missing RGB8 task schema".into()));
    }
    Ok(())
}

/// Phase 1 of replica startup: connect Engram, spawn the vLLM-Keel slave, load weights, and
/// verify advertised capabilities. Safe to run concurrently across independent local replicas.
pub fn spawn_vllm_deepseek_v41_session(
    cfg: &DeepSeekV41VllmSlaveConfig,
    layouts: &Layouts,
) -> Result<SpawnedDeepSeekV41Session, DeepSeekV41LaunchError> {
    let mut cfg = cfg.clone();
    cfg.apply_elastic_envelope();
    let cfg = &cfg;
    let vision_enabled = cfg.vision_enabled();
    let connect_start = std::time::Instant::now();
    let engram = connect_engram(cfg)?;
    let connect_time = connect_start.elapsed();
    let engram_meta_path = engram
        .as_ref()
        .and_then(|eng| eng.capabilities().meta_path.as_deref());
    let spawn_cfg = cfg
        .build_spawn_config(engram_meta_path)
        .map_err(DeepSeekV41LaunchError::Spawn)?;

    // Graph pre-capture writes dummy page zero; it cannot run against a
    // populated pool without an explicit non-destructive prepare contract.
    let restart = if cfg.enable_cuda_graph && !cfg.launch.dry_run {
        RestartMode::Negotiated
    } else {
        RestartMode::Reattach
    };
    register_packings(layouts).map_err(|e| OpenError::Invalid(e.to_string()))?;
    let kv_spec = cfg.pool_spec();
    let t_spawn0 = std::time::Instant::now();
    let mut client = keel_engine::SessionDriver::spawn_selected(
        spawn_cfg,
        keel_engine_protocol::SchedulerOwner::Step,
        restart,
        &kv_spec,
        layouts,
        |plan| {
            if let ExecutionSpec::Step(step) = &plan.execution {
                validate_neural_width(&step.speculation)?;
            }
            if vision_enabled {
                validate_vision_plan(plan)?;
            }
            Ok(())
        },
    )
    .map_err(DeepSeekV41LaunchError::Spawn)?;
    bind_feedback(&mut client).map_err(DeepSeekV41LaunchError::Spawn)?;
    if profile_startup() {
        eprintln!(
            "[startup-profile rust] {}: EngineClient::spawn={:.2}s engram_connect={:.3}s",
            cfg.launch.ep_name,
            t_spawn0.elapsed().as_secs_f64(),
            connect_time.as_secs_f64(),
        );
    }

    let caps = client.capabilities();
    if vision_enabled && !caps.has_feature(keel_engine_protocol::VISION_BATCH_V1) {
        return Err(DeepSeekV41LaunchError::Spawn(OpenError::Unsupported(
            "Vision requires batch_aux".into(),
        )));
    }
    cfg.launch
        .batch_settings()
        .check_engine(cfg.launch.role, caps)
        .map_err(DeepSeekV41LaunchError::Spawn)?;
    if !cfg.launch.no_draft {
        let max_k = cfg.launch.max_configured_spec_width();
        // The DEEPSEEK_V41 backend uses a four-token draft block unless it
        // declares a different per-member limit in its step offer.
        if max_k > caps.max_spec_tokens().unwrap_or(4) {
            return Err(DeepSeekV41LaunchError::Spawn(OpenError::Unsupported(
                "spec_width exceeds DEEPSEEK_V41 draft capacity".into(),
            )));
        }
    }

    Ok(SpawnedDeepSeekV41Session {
        cfg: cfg.clone(),
        client,
        engram,
        vision_enabled,
        kv_spec,
    })
}

/// Phase 2 of replica startup: allocate & attach Master-owned KV pools, run `Prepare`
/// (including CUDA Graph precapture), and compose Engram + Vision components.
pub fn bind_vllm_deepseek_v41_session(
    spawned: SpawnedDeepSeekV41Session,
    fabric: &Arc<Fabric>,
    layouts: &Arc<Layouts>,
    local_cache: Option<Arc<LocalCache>>,
) -> Result<(ManagedReplicaSpec, Arc<LocalCache>), DeepSeekV41LaunchError> {
    let SpawnedDeepSeekV41Session {
        cfg,
        client,
        engram,
        vision_enabled,
        kv_spec,
    } = spawned;

    register_packings(layouts).map_err(|e| OpenError::Invalid(e.to_string()))?;
    let t_bind0 = std::time::Instant::now();
    let prof = profile_startup();
    let caps = client.capabilities();
    let effective_engram_staging_bytes = if let Some(ref eng) = engram {
        if cfg.engram_staging_bytes == 0
            || (!cfg.launch.dry_run && cfg.engram_staging_bytes == DEFAULT_ENGRAM_STAGING_BYTES)
        {
            let ecaps = eng.capabilities();
            let ring_slots = (caps.max_queue_depth as usize).max(1) + 1;
            let bph = EngramRowFormat::PackedFp8E8m0.bytes_per_head(usize::from(ecaps.head_dim));
            let t = caps.max_batch_tokens.max(1) as usize;
            let min_total = ecaps
                .layer_ids
                .len()
                .checked_mul(t)
                .and_then(|n| n.checked_mul(usize::from(ecaps.n_hash_cols)))
                .and_then(|n| n.checked_mul(bph))
                .and_then(|n| n.checked_add(t.checked_next_multiple_of(64)?))
                .and_then(|n| n.checked_next_multiple_of(64))
                .and_then(|n| n.checked_mul(ring_slots))
                .and_then(|n| n.checked_next_multiple_of(1 << 20))
                .ok_or_else(|| {
                    DeepSeekV41LaunchError::EngramConfig("staging size overflow".into())
                })?;
            cfg.engram_staging_bytes
                .max(min_total)
                .max(DEFAULT_ENGRAM_STAGING_BYTES)
        } else {
            cfg.engram_staging_bytes
        }
    } else {
        cfg.engram_staging_bytes
    };

    let mut client = client;
    let mut components = Components::new(
        &DeepSeekV41EngineSpec {
            engram_uds: cfg.engram_uds.clone(),
            engram_format: EngramRowFormat::PackedFp8E8m0,
            engram_staging_bytes: effective_engram_staging_bytes,
            enable_vision: vision_enabled,
            media_buffer_bytes: cfg.media_buffer_bytes,
        },
        engram,
    );
    components.bind(&mut client)?;
    let session = EngineSession::bind_selected(client, fabric, layouts, local_cache, &kv_spec, &[])
        .map_err(|err| match err {
            KvPoolError::Engine(e) => DeepSeekV41LaunchError::Spawn(e),
            other => DeepSeekV41LaunchError::KvPool(other),
        })?;
    let t_after_kv_bind = std::time::Instant::now();

    let target = crate::custom::engine::ReplicaTarget {
        role: cfg.launch.role,
        tier: cfg.launch.tier.as_ref(),
        ep_name: &cfg.launch.ep_name,
    };
    let (mut spec, cache) = target.assemble(
        session,
        fabric,
        layouts,
        cfg.launch.batch_policy(),
        ReplicaConfig::default(),
        |builder| components.build(builder),
    )?;
    let replica = &mut spec.replica;
    let model_config = std::fs::read(cfg.launch.model_path.join("config.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok());
    let window = model_config
        .as_ref()
        .and_then(|c| c.get("text_config").unwrap_or(c).get("sliding_window"))
        .and_then(|n| n.as_u64())
        .unwrap_or_else(|| super::replay::Replay::default().window);
    replica.set_replay_adapter(super::replay::Replay {
        window,
        late_tail: super::replay::Replay::negotiated_tail(replica.capabilities()),
    })?;

    if vision_enabled && let Some(media) = replica.component_mut::<keel_engine::MediaComponent>() {
        media.set_plan_check(validate_vision_plan);
        cfg.configure_media_reuse(media);
    }
    if let Some(settings) = cfg.profile_settings() {
        replica.initialize_profiles(
            cfg.launch.role.can_decode(),
            settings.prefill,
            settings.decode,
            settings.require_decode_graph,
        )?;
    }
    if cfg.prefill_bf16_attn_proj {
        replica.set_restart_profile(|mode, cfg| {
            cfg.args.retain(|arg| arg != "--prefill-bf16-attn-proj");
            if mode != keel_engine_protocol::ExecMode::Decode {
                cfg.args.push("--prefill-bf16-attn-proj".into());
            }
        });
    }
    if prof {
        let t_end = std::time::Instant::now();
        eprintln!(
            "[startup-profile rust] {}: bind_total={:.2}s kv_and_prepare={:.2}s compose_engram={:.2}s",
            cfg.launch.ep_name,
            t_end.duration_since(t_bind0).as_secs_f64(),
            t_after_kv_bind.duration_since(t_bind0).as_secs_f64(),
            t_end.duration_since(t_after_kv_bind).as_secs_f64(),
        );
    }
    Ok((spec, cache))
}

/// Build one member of a node group and return its shared cache.
pub fn launch_vllm_deepseek_v41_session(
    cfg: &DeepSeekV41VllmSlaveConfig,
    fabric: &Arc<Fabric>,
    layouts: &Arc<Layouts>,
    local_cache: Option<Arc<LocalCache>>,
) -> Result<(ManagedReplicaSpec, Arc<LocalCache>), DeepSeekV41LaunchError> {
    let spawned = spawn_vllm_deepseek_v41_session(cfg, layouts)?;
    bind_vllm_deepseek_v41_session(spawned, fabric, layouts, local_cache)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serving_requires_explicit_opt_in_to_fatal_graph_misses() {
        for (policy, expected) in [(None, "0"), (Some("off"), "0"), (Some("1"), "1")] {
            let mut spawn = SpawnConfig::new("python");
            configure_graph_policy(&mut spawn, policy.map(std::ffi::OsStr::new)).unwrap();
            for name in [STRICT_GRAPHS, GRAPH_POLICY] {
                assert!(spawn.env.iter().any(|(k, v)| k == name && v == expected));
            }
        }
        let mut spawn = SpawnConfig::new("python");
        assert!(configure_graph_policy(&mut spawn, Some("typo".as_ref())).is_err());
    }

    #[test]
    fn elastic_fixed_pool_uses_the_resolved_role_budget() {
        for role in [
            keel_router::ReplicaRole::Prefill,
            keel_router::ReplicaRole::Decode,
        ] {
            let mut cfg = DeepSeekV41VllmSlaveConfig {
                elastic_pd: true,
                ..Default::default()
            };
            cfg.launch.role = role;
            cfg.launch.available_kv_bytes = Some(44 << 30);
            cfg.launch.prefill_available_kv_bytes = Some(24 << 30);
            cfg.launch.decode_available_kv_bytes = Some(24 << 30);
            cfg.apply_elastic_envelope();
            assert_eq!(cfg.pool_spec().memory.kv_cap, Some(24 << 30));
            let spawn = cfg.build_spawn_config(None).unwrap();
            assert!(
                spawn.args.windows(2).any(|a| {
                    a[0] == "--available-kv-bytes" && a[1] == (24u64 << 30).to_string()
                })
            );
        }
    }

    #[test]
    fn elastic_launch_rejects_inverted_inherited_budgets() {
        let mut cfg = DeepSeekV41VllmSlaveConfig {
            elastic_pd: true,
            ..Default::default()
        };
        cfg.launch.role = keel_router::ReplicaRole::Decode;
        cfg.launch.prefill_available_kv_bytes = Some(44 << 30);
        cfg.launch.decode_available_kv_bytes = Some(24 << 30);
        cfg.apply_elastic_envelope();
        assert!(matches!(
            cfg.build_spawn_config(None),
            Err(OpenError::Invalid(_))
        ));
    }

    #[test]
    fn symmetric_launch_reserves_both_roles_and_keeps_the_kv_budget() {
        for role in [
            keel_router::ReplicaRole::Decode,
            keel_router::ReplicaRole::Prefill,
        ] {
            let mut cfg = DeepSeekV41VllmSlaveConfig {
                elastic_pd: true,
                ..Default::default()
            };
            cfg.launch.role = role;
            cfg.launch.available_kv_bytes = Some(44 << 30);
            cfg.apply_elastic_envelope();
            let spawn = cfg.build_spawn_config(None).unwrap();
            let config = spawn
                .args
                .windows(2)
                .find(|a| a[0] == "--config-json")
                .unwrap();
            let json: serde_json::Value = serde_json::from_str(&config[1]).unwrap();
            assert_eq!(
                json["elastic_initial_role"],
                if role.can_decode() {
                    "consume"
                } else {
                    "produce"
                }
            );
            assert_eq!(json["prefill_max_members"], 256);
            assert_eq!(json["decode_max_rows"], 2048);
            assert_eq!(cfg.launch.max_batch_tokens, 16384);
            assert_eq!(cfg.launch.max_seqs, 512);
            assert_eq!(cfg.launch.pool_spec().memory.kv_cap, Some(44 << 30));
            assert!(spawn.args.contains(&"--enable-vision".to_owned()));
            assert!(spawn.args.contains(&"--enable-cuda-graph".to_owned()));
            assert!(cfg.build_media_component(Default::default()).is_some());
        }
    }

    #[test]
    fn neural_split_capacity_is_bounded_at_selection() {
        let split = |max_width| SpeculationSupport::SplitDraftVerify {
            max_width,
            uniform_width: true,
        };
        validate_neural_width(&SpeculationSupport::None).unwrap();
        validate_neural_width(&split(5)).unwrap();
        assert!(matches!(
            validate_neural_width(&split(6)),
            Err(OpenError::Unsupported(_))
        ));
    }

    #[test]
    fn fixed_neural_capture_is_paired_with_wide_host_verify() {
        let cfg = DeepSeekV41VllmSlaveConfig {
            launch: LaunchConfig {
                max_seqs: 8,
                spec_width: 5,
                ..Default::default()
            },
            enable_cuda_graph: true,
            ..Default::default()
        };
        let mut spawn = SpawnConfig::new(&cfg.launch.python_bin);
        cfg.configure_adaptive_spec_env(&mut spawn, None, Some(5));
        assert!(spawn.env.is_empty());
        cfg.configure_adaptive_spec_env(&mut spawn, None, Some(7));
        assert_eq!(
            spawn.env,
            vec![(ADAPTIVE_SPEC_WIDTHS_ENV.into(), "8:5".into())]
        );
    }

    #[test]
    fn capture_uses_configured_draft_width_or_explicit_operator_plan() {
        let mut cfg = DeepSeekV41VllmSlaveConfig {
            launch: LaunchConfig {
                spec_width: 2,
                ..Default::default()
            },
            enable_cuda_graph: true,
            ..Default::default()
        };
        let mut spawn = SpawnConfig::new(&cfg.launch.python_bin);
        cfg.configure_graphs(&mut spawn, None, None);
        assert_eq!(spawn.env, vec![(CAPTURE_WIDTHS.into(), "2".into())]);
        let mut inherited = SpawnConfig::new(&cfg.launch.python_bin);
        cfg.configure_graphs(&mut inherited, Some(std::ffi::OsStr::new("4,3,2")), None);
        assert!(inherited.env.is_empty());
        cfg.launch.no_draft = true;
        let mut target_only = SpawnConfig::new(&cfg.launch.python_bin);
        cfg.configure_graphs(&mut target_only, None, None);
        assert!(target_only.env.is_empty());

        // Adaptive spec widths export unique non-zero widths reachable for 1..=max_seqs, sorted descending.
        let adapt_cfg = DeepSeekV41VllmSlaveConfig {
            launch: LaunchConfig {
                max_seqs: 512,
                adaptive_spec_widths: vec![(64, 4), (256, 3), (512, 2), (1024, 0)],
                ..Default::default()
            },
            enable_cuda_graph: true,
            ..Default::default()
        };
        assert_eq!(adapt_cfg.launch.max_configured_spec_width(), 4);
        let disabled = DeepSeekV41VllmSlaveConfig {
            launch: LaunchConfig {
                no_draft: true,
                ..adapt_cfg.launch.clone()
            },
            ..adapt_cfg.clone()
        };
        assert_eq!(disabled.launch.max_configured_spec_width(), 0);
        assert!(
            disabled
                .launch
                .batch_policy()
                .adaptive_spec_widths
                .is_empty()
        );
        let mut adapt_spawn = SpawnConfig::new(&adapt_cfg.launch.python_bin);
        adapt_cfg.configure_adaptive_spec_env(&mut adapt_spawn, None, None);
        adapt_cfg.configure_graphs(&mut adapt_spawn, None, None);
        assert_eq!(
            adapt_spawn.env,
            vec![
                (
                    ADAPTIVE_SPEC_WIDTHS_ENV.into(),
                    "64:4,256:3,512:2,1024:0".into()
                ),
                (CAPTURE_WIDTHS.into(), "4,3,2".into()),
            ]
        );

        // When max_seqs=128, tiers above 256 (e.g. 512->2) are unreachable and excluded.
        let adapt_128 = DeepSeekV41VllmSlaveConfig {
            launch: LaunchConfig {
                max_seqs: 128,
                ..adapt_cfg.launch.clone()
            },
            ..adapt_cfg.clone()
        };
        let mut adapt_128_spawn = SpawnConfig::new(&adapt_128.launch.python_bin);
        adapt_128.configure_adaptive_spec_env(&mut adapt_128_spawn, None, None);
        adapt_128.configure_graphs(&mut adapt_128_spawn, None, None);
        assert_eq!(
            adapt_128_spawn.env,
            vec![
                (
                    ADAPTIVE_SPEC_WIDTHS_ENV.into(),
                    "64:4,256:3,512:2,1024:0".into()
                ),
                (CAPTURE_WIDTHS.into(), "4,3".into()),
            ]
        );

        // Explicit operator override of KEEL_DEEPSEEK_V41_ADAPTIVE_SPEC_WIDTHS is preserved.
        let mut adapt_override = SpawnConfig::new(&adapt_cfg.launch.python_bin);
        adapt_cfg.configure_adaptive_spec_env(
            &mut adapt_override,
            Some(std::ffi::OsStr::new("64:4,256:3,384:2,512:1")),
            Some(7),
        );
        assert!(adapt_override.env.is_empty());

        // no_draft suppresses KEEL_DEEPSEEK_V41_ADAPTIVE_SPEC_WIDTHS export.
        let mut no_draft_spawn = SpawnConfig::new(&disabled.launch.python_bin);
        disabled.configure_adaptive_spec_env(&mut no_draft_spawn, None, Some(7));
        assert!(no_draft_spawn.env.is_empty());
    }

    #[test]
    fn configure_graphs_auto_exports_checkpoint_banned_count_unless_overridden() {
        use super::super::tokens::{
            ASSISTANT, BOS, DSML, END_THINK, EOS, IMAGE, REMINDER, SYSTEM, TASKS, THINK, USER,
        };
        let dir = std::env::temp_dir().join(format!(
            "keel-deepseek-v41-banned-precapture-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut added = Vec::new();
        let mut next_id = 100u32;
        for tok in [
            BOS, EOS, SYSTEM, USER, ASSISTANT, THINK, END_THINK, DSML, IMAGE, REMINDER,
        ]
        .into_iter()
        .chain(TASKS.map(|(_, t)| t))
        {
            added.push(serde_json::json!({"id": next_id, "content": tok}));
            next_id += 1;
        }
        // Add 20 extra reserved special tokens (all banned).
        for i in 0..20 {
            added.push(serde_json::json!({
                "id": next_id,
                "content": format!("<｜reserved_{i}｜>")
            }));
            next_id += 1;
        }
        std::fs::write(
            dir.join("tokenizer.json"),
            serde_json::to_vec(&serde_json::json!({"added_tokens": added})).unwrap(),
        )
        .unwrap();

        // 10 core + 6 tasks + 20 reserved = 36 added; EOS, END_THINK, DSML are allowed -> 33 banned.
        assert_eq!(
            super::super::tokens::checkpoint_banned_token_count(&dir),
            Some(33)
        );

        let cfg = DeepSeekV41VllmSlaveConfig {
            launch: LaunchConfig {
                model_path: dir.clone(),
                no_draft: true,
                ..Default::default()
            },
            enable_cuda_graph: true,
            ..Default::default()
        };
        let mut spawn = SpawnConfig::new(&cfg.launch.python_bin);
        cfg.configure_graphs(&mut spawn, None, None);
        assert_eq!(spawn.env, vec![(CAPTURE_BANNED_COUNT.into(), "33".into())]);

        // Explicit operator override (even "0") must not be overwritten.
        let mut overridden = SpawnConfig::new(&cfg.launch.python_bin);
        cfg.configure_graphs(&mut overridden, None, Some(std::ffi::OsStr::new("0")));
        assert!(overridden.env.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn direct_launch_checks_retained_handoff_capacity() {
        let mut cfg = DeepSeekV41VllmSlaveConfig {
            launch: LaunchConfig {
                handoff_slots: 1,
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(cfg.build_spawn_config(None).is_err());
        cfg.launch.role = ReplicaRole::Decode;
        assert!(cfg.build_spawn_config(None).is_ok());
        cfg.launch.handoff_slots = 0;
        assert!(cfg.build_spawn_config(None).is_err());
    }

    #[test]
    fn vision_requires_the_model_schema_even_with_aux_concurrency() {
        let offer =
            keel_engine_mock::MockConfig::default().offer(keel_engine_protocol::SessionId([0; 16]));
        let mut plan = keel_engine::select_plan(
            &offer,
            keel_engine_protocol::SchedulerOwner::Step,
            RestartMode::Negotiated,
        )
        .unwrap();
        assert!(plan.aux.max_concurrency > 0);
        plan.aux.input_formats = vec!["RGB8".into()];
        assert!(validate_vision_plan(&plan).is_err());
    }

    #[test]
    fn production_engram_requires_a_matching_checkpoint_and_layout() {
        let config = serde_json::json!({
            "engram_layer_ids": [1, 14],
            "engram_head_dim": 64,
            "text_config": { "engram_head_dim": 128 }
        });
        let root =
            std::env::temp_dir().join(format!("keel-engram-checkpoint-{}", std::process::id()));
        let path = root.as_path();
        std::fs::create_dir_all(path).unwrap();
        let weights = path.join("model.safetensors");
        std::fs::write(&weights, b"test").unwrap();
        let mut caps = EngramCapabilities {
            protocol_version: 1,
            layer_ids: vec![1, 14],
            head_dim: 128,
            n_hash_cols: 24,
            max_ngram_size: 4,
            lookback_depth: 3,
            total_table_bytes: 1 << 20,
            checkpoint_id: None,
            meta_path: None,
        };
        assert!(validate_engram(&config, path, None).is_err());
        assert!(validate_engram(&config, path, Some(&caps)).is_err());
        caps.checkpoint_id = Some(checkpoint_identity(path).unwrap());
        validate_engram(&config, path, Some(&caps)).unwrap();
        caps.n_hash_cols = 8;
        assert!(validate_engram(&config, path, Some(&caps)).is_err());
        caps.n_hash_cols = 24;
        std::fs::write(&weights, b"replacement").unwrap();
        assert!(validate_engram(&config, path, Some(&caps)).is_err());
        validate_engram(&serde_json::json!({}), path, None).unwrap();
        std::fs::remove_file(weights).unwrap();
        std::fs::remove_dir(path).unwrap();
    }

    #[test]
    fn spawn_config_forwards_idle_gpu_utilization_and_validates() {
        let mut cfg = DeepSeekV41VllmSlaveConfig {
            launch: LaunchConfig {
                idle_gpu_utilization: Some(0.95),
                ..Default::default()
            },
            ..Default::default()
        };
        let spawn = cfg.build_spawn_config(None).unwrap();
        let pos = spawn
            .args
            .iter()
            .position(|a| a == "--idle-gpu-utilization")
            .expect("flag present");
        assert_eq!(spawn.args[pos + 1], "0.95");

        cfg.launch.idle_gpu_utilization = Some(0.0);
        let disabled = cfg.build_spawn_config(None).unwrap();
        assert!(!disabled.args.contains(&"--idle-gpu-utilization".to_owned()));

        cfg.launch.idle_gpu_utilization = Some(0.800000001);
        let precise = cfg.build_spawn_config(None).unwrap();
        assert_eq!(precise.args[pos + 1], "0.800000001");

        for invalid in [1.2, 1.000000001, -1e-50, f64::NAN, f64::INFINITY] {
            cfg.launch.idle_gpu_utilization = Some(invalid);
            assert!(cfg.build_spawn_config(None).is_err());
        }
    }
}

fn bind_feedback(client: &mut keel_engine::SessionDriver) -> Result<(), OpenError> {
    use keel_engine_protocol::*;
    let Some(id) = client.extensions().lookup(
        "vendor.deepseek_v41",
        "confidence_mass",
        ExtensionScope::Result,
        ExtensionDirection::EngineToNode,
    ) else {
        return Ok(());
    };
    let descriptor = client.extensions().get(id).unwrap().clone();
    if descriptor.schema_digest != sha256_hex(b"vendor.deepseek_v41.confidence_mass:result:v1")
        || descriptor.cardinality != ExtensionCardinality::Singleton
        || descriptor.max_bytes < 8
    {
        return Err(OpenError::Invalid(
            "invalid confidence result schema".into(),
        ));
    }
    client.bind_step_result(&descriptor, decode_feedback)
}

fn decode_feedback(
    bytes: &[u8],
    members: &[keel_engine_protocol::StepMember],
    out: &mut keel_engine::StepFeedback,
) -> Result<(), &'static str> {
    if members.is_empty() || (bytes.len() != 8 && bytes.len() != 8 + members.len()) {
        return Err("invalid confidence result length");
    }
    let value = |i: usize| f32::from(u16::from_le_bytes([bytes[i], bytes[i + 1]])) / 10000.0;
    for (width, offset) in [(3, 0), (4, 2), (5, 4)] {
        let mass = value(offset);
        if mass > f32::from(width) {
            return Err("invalid expected proposal count");
        }
        out.expected_drafts.insert(width, mass);
    }
    if value(6) > 1.0 {
        return Err("invalid survival probability");
    }
    out.survival.insert(5, value(6));
    out.selected_k
        .extend(bytes[8..].iter().copied().map(u16::from));
    Ok(())
}
