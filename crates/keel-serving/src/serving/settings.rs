//! Settings shared by embedded and command-line assembly.
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServeMode {
    AllInOne,
    Router,
    Gateway,
    Node,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeRole {
    Hybrid,
    Prefill,
    Decode,
    Both,
}

impl NodeRole {
    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::Hybrid => "hybrid",
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Both => "both",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvBackingMode {
    Auto,
    Host,
    Cuda,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoragePoolSpec {
    pub file_lifetime: crate::config::FileLifetime,
    pub priority: u16,
    pub dir: PathBuf,
    pub size_bytes: u64,
}

/// Typed settings for a single host or an independently assembled role.
#[derive(Debug, Clone)]
pub struct StandaloneConfig<D: Deployment> {
    /// Local command and limits for the preprocessing worker.
    pub constraint_pool: Option<keel_preprocess::PoolConfig>,
    /// Require compiled jobs at a standalone router.
    pub require_compiled_constraints: bool,
    pub hooks: Vec<crate::hooks::HookConfig>,
    pub mode: ServeMode,
    pub bind: SocketAddr,
    pub proc_name: Option<String>,
    pub link_listen: Option<LinkAddr>,
    pub link_advertise: Option<String>,
    pub router_peer: String,
    pub router_ep: String,
    pub transport_addr: Option<String>,
    pub enable_rdma: bool,
    pub rdma_nics: Vec<String>,
    pub role: NodeRole,
    pub tier: String,
    pub replica_tiers: Vec<String>,
    pub qos: ServiceConfig,
    pub admission: keel_gateway::AdmissionConfig,
    pub model_path: Option<PathBuf>,
    pub model_id: String,
    /// Restrict a standalone router to `model_id`. Other modes always use it.
    pub model_id_explicit: bool,
    pub backend: BackendOptions<D>,
    pub dry_run: bool,
    pub mock: bool,
    pub tp: u32,
    pub replicas: u32,
    pub cuda_devices: Vec<String>,
    pub page_tokens: u32,
    pub max_seqs: u32,
    pub max_batch_tokens: u32,
    pub available_kv_bytes: Option<u64>,
    pub kv_backing: KvBackingMode,
    pub gpu_direct_rdma: bool,
    pub idle_gpu_utilization: Option<f64>,
    pub no_draft: bool,
    pub spec_width: u16,
    pub adaptive_spec_widths: Vec<(usize, u16)>,
    pub prefill_chunk: u32,
    pub prefill_coalesce_ms: u32,
    pub max_prefill_late_rows: u32,
    pub lookahead: bool,
    pub startup_timeout: Duration,
    pub handoff_slots: u32,
    pub host_warm_slots: u32,
    pub host_warm_bytes: Option<u64>,
    pub host_cold_slots: u32,
    pub host_cold_bytes: Option<u64>,
    pub host_local_frontier_bytes: u64,
    pub host_pool_frontier_bytes: u64,
    pub handoff_staging_slots: u32,
    pub storage_pools: Vec<StoragePoolSpec>,
    pub cost: keel_qos::cost::CostConfig,
    pub min_gather_tokens: u32,
    pub min_frontier_branch_tokens: u32,
    pub handoff_select_lead_steps: u32,
    pub handoff_transfer_lead_steps: u32,
    pub prefill: keel_scheduling::PrefillAssemblyConfig,
    pub max_outbound_pending_frames: usize,
    pub max_outbound_pending_bytes: usize,
    pub enable_vision: bool,
    pub media_buffer_bytes: usize,
    pub media_fetch_timeout_ms: u64,
    pub media_url_text_fallback: bool,
    pub media_max_images: Option<usize>,
    pub media_max_bytes: Option<usize>,
    pub stash_bytes: u64,
    pub chunk_cache_bytes: u64,
    pub chunk_fetch_timeout_ms: u64,
    pub chunk_cache: ChunkCacheConfig,
    pub with_preprocess: bool,
    pub fixed_preprocess: bool,
    pub preprocess_ep: String,
    pub gateway_id: u16,
    pub worker_threads: usize,
    pub drain_timeout: Duration,
}

impl<D: Deployment> Default for StandaloneConfig<D> {
    fn default() -> Self {
        Self {
            mode: ServeMode::AllInOne,
            constraint_pool: None,
            require_compiled_constraints: false,
            hooks: Vec::new(),
            bind: "127.0.0.1:8000".parse().unwrap(),
            proc_name: None,
            link_listen: None,
            link_advertise: None,
            router_peer: "router@tcp:127.0.0.1:9000".into(),
            router_ep: "router".into(),
            transport_addr: None,
            enable_rdma: false,
            rdma_nics: Vec::new(),
            role: NodeRole::Prefill,
            tier: "default".into(),
            replica_tiers: Vec::new(),
            qos: Default::default(),
            admission: Default::default(),
            model_path: None,
            model_id: D::MODEL_ID.into(),
            model_id_explicit: false,
            backend: Default::default(),
            dry_run: false,
            mock: false,
            tp: 1,
            replicas: 1,
            cuda_devices: Vec::new(),
            page_tokens: D::PAGE_TOKENS,
            max_seqs: 16,
            max_batch_tokens: 4096,
            available_kv_bytes: None,
            kv_backing: KvBackingMode::Auto,
            gpu_direct_rdma: false,
            idle_gpu_utilization: None,
            no_draft: false,
            spec_width: 0,
            adaptive_spec_widths: Vec::new(),
            prefill_chunk: 0,
            prefill_coalesce_ms: 2,
            max_prefill_late_rows: keel_engine::sched::DEFAULT_MAX_PREFILL_LATE_ROWS,
            lookahead: true,
            startup_timeout: Duration::from_secs(600),
            handoff_slots: 16,
            host_warm_slots: 0,
            host_warm_bytes: None,
            host_cold_slots: 0,
            host_cold_bytes: None,
            host_local_frontier_bytes: 0,
            host_pool_frontier_bytes: 0,
            handoff_staging_slots: 0,
            storage_pools: Vec::new(),
            cost: Default::default(),
            min_gather_tokens: 512,
            min_frontier_branch_tokens: 512,
            handoff_select_lead_steps: 2,
            handoff_transfer_lead_steps: 1,
            prefill: Default::default(),
            max_outbound_pending_frames: 256,
            max_outbound_pending_bytes: 16 << 20,
            enable_vision: false,
            media_buffer_bytes: 16 << 20,
            media_fetch_timeout_ms: 15_000,
            media_url_text_fallback: false,
            media_max_images: None,
            media_max_bytes: None,
            stash_bytes: 128 << 20,
            chunk_cache_bytes: 256 << 20,
            chunk_fetch_timeout_ms: 50,
            chunk_cache: Default::default(),
            with_preprocess: false,
            fixed_preprocess: false,
            preprocess_ep: "preprocess".into(),
            gateway_id: 1,
            worker_threads: 4,
            drain_timeout: Duration::from_secs(10),
        }
    }
}

impl<D: Deployment> StandaloneConfig<D> {
    pub(super) fn hook_role(&self) -> crate::hooks::ServiceRole {
        use crate::hooks::ServiceRole;
        match self.mode {
            ServeMode::AllInOne => ServiceRole::AllInOne,
            ServeMode::Node => ServiceRole::StandaloneNode,
            ServeMode::Router => ServiceRole::Router,
            ServeMode::Gateway => ServiceRole::Gateway,
        }
    }
    pub fn validate(&self) -> Result<(), String> {
        crate::hooks::validate_role(&self.hooks, self.hook_role())?;
        if self.mode == ServeMode::Gateway && self.fixed_preprocess && !self.with_preprocess {
            return Err("fixed_preprocess requires an embedded preprocessing worker".into());
        }
        if let Some(pool) = &self.constraint_pool {
            if self.mode == ServeMode::Router
                || (self.mode != ServeMode::AllInOne && !self.with_preprocess)
            {
                return Err("constraint_pool requires a local preprocessing worker".into());
            }
            pool.validate()?;
        }
        if self.require_compiled_constraints && self.mode != ServeMode::Router {
            return Err("require_compiled_constraints belongs on a standalone router".into());
        }
        self.prefill.validate()?;
        crate::config::validate_drain_timeout(self.drain_timeout)?;
        if !matches!(self.tp.checked_mul(self.replicas), Some(1..=65536)) {
            return Err("local tp times replicas must be in 1..=65536 per role".into());
        }
        if self.worker_threads == 0 {
            return Err("worker_threads must be positive".into());
        }
        crate::config::validate_idle_gpu_utilization(
            "idle_gpu_utilization",
            self.idle_gpu_utilization,
        )?;
        self.cost.validate()?;
        self.qos.validate()?;
        self.admission.validate(
            HttpConfig::default().max_concurrent_requests,
            self.stash_bytes,
        )?;
        if self.mock && self.dry_run {
            return Err("--mock and --dry-run are mutually exclusive".into());
        }
        if !self.no_draft {
            keel_scheduling::validate_spec_widths(
                self.spec_width,
                &self.adaptive_spec_widths,
                self.max_batch_tokens,
            )?;
        }
        if self.handoff_select_lead_steps < self.handoff_transfer_lead_steps {
            return Err(format!(
                "--handoff-select-lead-steps ({}) must be >= --handoff-transfer-lead-steps ({})",
                self.handoff_select_lead_steps, self.handoff_transfer_lead_steps
            ));
        }
        if self.host_warm_slots > 0 && self.host_warm_bytes.is_some() {
            return Err("--host-warm-slots and --host-warm-bytes are mutually exclusive".into());
        }
        if self.host_cold_slots > 0 && self.host_cold_bytes.is_some() {
            return Err("--host-cold-slots and --host-cold-bytes are mutually exclusive".into());
        }
        let has_decoder = self.mode == ServeMode::AllInOne
            || (self.mode == ServeMode::Node && self.role != NodeRole::Prefill);
        if !self.replica_tiers.is_empty()
            && (!has_decoder
                || self.replica_tiers.len() != self.replicas.max(1) as usize
                || self.replica_tiers.iter().any(String::is_empty))
        {
            return Err("--replica-tiers requires one name per Decode or Hybrid replica".into());
        }
        if !self.qos.scheduling.groups.is_empty() {
            self.qos
                .scheduling
                .validate_queue(&RouterConfig::default())?;
            if !matches!(self.mode, ServeMode::Router | ServeMode::AllInOne) {
                return Err("--qos-config belongs on the router or all-in-one process".into());
            }
            if self.mode == ServeMode::AllInOne {
                for tier in self.replica_tiers.iter().chain([&self.tier]) {
                    if self.qos.scheduling.group(tier).is_none() {
                        return Err(format!("undeclared QoS tier '{tier}'"));
                    }
                }
                if !self.replica_tiers.is_empty() && !self.replica_tiers.contains(&self.tier) {
                    return Err("--tier must be served by one of --replica-tiers".into());
                }
            }
        }
        Ok(())
    }
}
