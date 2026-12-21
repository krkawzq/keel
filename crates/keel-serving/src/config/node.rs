use super::*;
use keel_router::{GpuInfo, StorageVolumeSpec};

#[derive(Serialize, Deserialize)]
#[serde(remote = "keel_node::DisconnectPolicy", rename_all = "snake_case")]
enum Disconnect {
    Exit,
    Rejoin,
    AwaitController,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminationMode {
    GracefulShutdown,
    Immediate,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NodeLifecycleConfig {
    /// A supervisor will replace the process and all its registrations.
    pub exit_on_kv_loss: bool,
    pub shutdown_hook_reserve_secs: u64,
    #[serde(with = "Disconnect")]
    pub on_disconnect: keel_node::DisconnectPolicy,
    pub on_sigterm: TerminationMode,
    pub shutdown_timeout_secs: u64,
}

impl Default for NodeLifecycleConfig {
    fn default() -> Self {
        Self {
            exit_on_kv_loss: false,
            on_disconnect: keel_node::DisconnectPolicy::Rejoin,
            on_sigterm: TerminationMode::GracefulShutdown,
            shutdown_timeout_secs: 300,
            shutdown_hook_reserve_secs: 0,
        }
    }
}

impl NodeLifecycleConfig {
    pub fn timeout(&self) -> Duration {
        match self.on_sigterm {
            TerminationMode::GracefulShutdown => Duration::from_secs(self.shutdown_timeout_secs),
            TerminationMode::Immediate => Duration::ZERO,
        }
    }
}

/// Node daemon identity and control-plane connection (`[node]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct NodeIdentityConfig {
    pub name: String,
    pub link_session_timeout_secs: std::num::NonZeroU32,
    pub master: String,
    pub router_ep: String,
    pub control_ep: String,
    pub link_listen: Option<String>,
    pub link_advertise: Option<String>,
    pub transport_addr: Option<String>,
    pub role_hint: Option<String>,
    pub labels: BTreeMap<String, String>,
    pub worker_threads: usize,
    pub heartbeat_interval_ms: u64,
    pub lifecycle: NodeLifecycleConfig,
}

impl Default for NodeIdentityConfig {
    fn default() -> Self {
        Self {
            name: String::new(),
            link_session_timeout_secs: std::num::NonZeroU32::new(15).unwrap(),
            master: "master@tcp:127.0.0.1:19000".into(),
            router_ep: "router".into(),
            control_ep: "node".into(),
            link_listen: None,
            link_advertise: None,
            transport_addr: None,
            role_hint: None,
            labels: BTreeMap::new(),
            worker_threads: 4,
            heartbeat_interval_ms: 200,
            lifecycle: NodeLifecycleConfig::default(),
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileLifetime {
    #[default]
    Persistent,
    Ephemeral,
}

/// L3 storage volume declared in `node.toml` (`[[hardware.storage]]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct NodeStorageConfig {
    pub file_lifetime: FileLifetime,
    pub path: PathBuf,
    pub priority: u16,
    pub scope: String,
    pub max_bytes: ByteSize,
}

impl Default for NodeStorageConfig {
    fn default() -> Self {
        Self {
            file_lifetime: FileLifetime::Persistent,
            path: PathBuf::new(),
            priority: 0,
            scope: "local".into(),
            max_bytes: ByteSize(0),
        }
    }
}

/// Node hardware inventory and local runtime paths (`[hardware]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, bound = "")]
pub struct NodeHardwareConfig<D: Profile> {
    pub cuda_devices: Vec<String>,
    pub enable_rdma: bool,
    pub rdma_nics: Vec<String>,
    pub gpu_direct_rdma: Option<bool>,
    /// Optional node-local override for expected idle GPU utilization ratio in `[0.0, 1.0]`
    /// (`None` inherits role/model config, `Some(0.0)` explicitly disables on this node).
    #[serde(default, deserialize_with = "deserialize_idle_gpu_utilization")]
    pub idle_gpu_utilization: Option<f64>,
    pub host_kv_budget: ByteSize,
    /// Unallocated space to retain per filesystem when advertising L3 volumes.
    pub storage_reserve_bytes: ByteSize,
    #[serde(flatten)]
    pub backend: D::Hardware,
    pub storage: Vec<NodeStorageConfig>,
}

impl<D: Profile> NodeHardwareConfig<D> {
    /// The fabric and shareable CUDA KV allocations must agree on RDMA support.
    pub fn use_gpudirect(&self) -> bool {
        self.gpu_direct_rdma.unwrap_or(
            (self.enable_rdma || !self.rdma_nics.is_empty()) && !self.cuda_devices.is_empty(),
        )
    }
}

impl<D: Profile> Default for NodeHardwareConfig<D> {
    fn default() -> Self {
        Self {
            cuda_devices: Vec::new(),
            enable_rdma: false,
            rdma_nics: Vec::new(),
            gpu_direct_rdma: None,
            idle_gpu_utilization: None,
            host_kv_budget: ByteSize(0),
            storage_reserve_bytes: ByteSize(0),
            backend: Default::default(),
            storage: Vec::new(),
        }
    }
}

/// Root configuration loaded from `node.toml`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, bound = "")]
pub struct NodeConfig<D: Profile> {
    /// Local command and limits for the preprocessing worker.
    pub constraint_pool: Option<keel_preprocess::PoolConfig>,
    pub hooks: Vec<crate::hooks::HookConfig>,
    pub observability: keel_observability::Config,
    pub node: NodeIdentityConfig,
    pub hardware: NodeHardwareConfig<D>,
    pub affinity: CpuAffinityConfig,
}

impl<D: Profile> NodeConfig<D> {
    pub fn from_toml_str(input: &str) -> Result<Self, String> {
        let cfg: Self = toml::from_str(input).map_err(|e| format!("parse node.toml: {e}"))?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("read node config '{}': {e}", path.display()))?;
        Self::from_toml_str(&raw)
    }

    pub fn validate(&self) -> Result<(), String> {
        self.affinity.validate()?;
        if let Some(pool) = &self.constraint_pool {
            pool.validate()?;
        }
        self.observability.validate()?;
        crate::hooks::validate_role(&self.hooks, crate::hooks::ServiceRole::Node)?;
        let lifecycle = &self.node.lifecycle;
        if lifecycle.shutdown_hook_reserve_secs != 0
            && lifecycle.shutdown_hook_reserve_secs >= lifecycle.timeout().as_secs()
        {
            return Err(
                "shutdown_hook_reserve_secs must be less than the graceful shutdown timeout".into(),
            );
        }
        if lifecycle.on_sigterm == TerminationMode::GracefulShutdown
            && (lifecycle.timeout().is_zero()
                || std::time::Instant::now()
                    .checked_add(lifecycle.timeout())
                    .is_none())
        {
            return Err("node.lifecycle.shutdown_timeout_secs must be positive and fit a monotonic deadline".into());
        }
        if let Some(ref hint) = self.node.role_hint {
            let h = hint.trim().to_ascii_lowercase();
            if !h.is_empty()
                && !matches!(
                    h.as_str(),
                    "prefill" | "p" | "decode" | "d" | "both" | "pd" | "hybrid" | "auto"
                )
            {
                return Err(format!(
                    "invalid node.role_hint '{hint}' (expected prefill, decode, both, hybrid, or auto)"
                ));
            }
        }
        if keel_node::devices::validate_gpu_groups(&self.hardware.cuda_devices, std::iter::empty())
            .is_err()
        {
            return Err("hardware.cuda_devices must be distinct, nonempty device IDs".into());
        }
        validate_idle_gpu_utilization(
            "hardware.idle_gpu_utilization",
            self.hardware.idle_gpu_utilization,
        )?;
        for s in &self.hardware.storage {
            let scope = parse_storage_scope(&s.scope)?;
            if s.file_lifetime == FileLifetime::Ephemeral && scope != StorageScope::Local {
                return Err("ephemeral storage requires local scope".into());
            }
            if self
                .hardware
                .storage
                .iter()
                .any(|other| other.path == s.path && other.file_lifetime != s.file_lifetime)
            {
                return Err("conflicting storage lifetimes for one path".into());
            }
            if s.path.as_os_str().is_empty() {
                return Err("hardware.storage entry has empty path".into());
            }
            if s.max_bytes.as_u64() == 0 {
                return Err(format!(
                    "hardware.storage '{}' must have positive max_bytes",
                    s.path.display()
                ));
            }
        }
        Ok(())
    }

    /// Builds the model-agnostic [`HardwareInventory`] reported in `NODE_HELLO`.
    pub fn build_inventory(&self) -> Result<HardwareInventory, String> {
        let gpus = self
            .hardware
            .cuda_devices
            .iter()
            .enumerate()
            .map(|(idx, dev)| GpuInfo {
                ordinal: idx as u32,
                device_id: dev.clone(),
                name: String::new(),
                vram_bytes: 0,
            })
            .collect();
        let mut storage_volumes = Vec::with_capacity(self.hardware.storage.len());
        let mut remaining = std::collections::HashMap::new();
        let reserve = self.hardware.storage_reserve_bytes.as_u64();
        for s in &self.hardware.storage {
            let scope = parse_storage_scope(&s.scope)?;
            let mut max_bytes = s.max_bytes.as_u64();
            if reserve > 0 {
                let (device, available) = match storage_available(&s.path) {
                    Ok(stats) => stats,
                    Err(error) => {
                        eprintln!("L3 skipped {}: {error}", s.path.display());
                        continue;
                    }
                };
                let free = remaining.entry(device).or_insert(available);
                max_bytes = storage_budget(free, max_bytes, reserve);
                if max_bytes < s.max_bytes.as_u64() {
                    eprintln!(
                        "L3 {} limited to {max_bytes} bytes with reserve {reserve}",
                        s.path.display()
                    );
                }
                if max_bytes == 0 {
                    continue;
                }
            }
            storage_volumes.push(StorageVolumeSpec {
                path: s.path.to_string_lossy().into_owned(),
                priority: s.priority,
                scope,
                max_bytes,
            });
        }
        let cpu_cores = std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(self.node.worker_threads.max(1) as u32);
        let host_mem_bytes =
            detect_host_mem_bytes().unwrap_or(self.hardware.host_kv_budget.as_u64());
        let mut inventory = HardwareInventory {
            gpus,
            cpu_cores,
            host_mem_bytes,
            host_kv_budget_bytes: self.hardware.host_kv_budget.as_u64(),
            storage_volumes,
            rdma_nics: self.hardware.rdma_nics.clone(),
            has_preprocess_cap: true,
            ..Default::default()
        };
        D::describe(&self.hardware.backend, &mut inventory);
        Ok(inventory)
    }
}

fn detect_host_mem_bytes() -> Option<u64> {
    let raw = fs::read_to_string("/proc/meminfo").ok()?;
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return kb.checked_mul(1024);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn link_timeouts_and_transport_retirement_are_independent() {
        for value in [0, -1] {
            let text = format!("link_session_timeout_secs={value}");
            assert!(toml::from_str::<MasterClusterConfig>(&text).is_err());
            assert!(toml::from_str::<NodeIdentityConfig>(&text).is_err());
        }
        let text = "link_session_timeout_secs=90";
        let master: MasterClusterConfig = toml::from_str(text).unwrap();
        let node: NodeIdentityConfig =
            toml::from_str(&format!("{text}\n[lifecycle]\nexit_on_kv_loss=true")).unwrap();
        assert_eq!(master.link_session_timeout_secs.get(), 90);
        assert_eq!(
            node.link_session_timeout_secs,
            master.link_session_timeout_secs
        );
        assert!(node.lifecycle.exit_on_kv_loss);
        assert_eq!(
            node.lifecycle.on_disconnect,
            keel_node::DisconnectPolicy::Rejoin
        );
        assert!(!NodeLifecycleConfig::default().exit_on_kv_loss);
    }

    #[test]
    fn disconnect_and_termination_modes_are_independent() {
        let cfg: NodeIdentityConfig = toml::from_str(
            "[lifecycle]\non_disconnect='await_controller'\nshutdown_timeout_secs=9",
        )
        .unwrap();
        assert_eq!(
            cfg.lifecycle.on_disconnect,
            keel_node::DisconnectPolicy::AwaitController
        );
        assert_eq!(cfg.lifecycle.timeout(), Duration::from_secs(9));
        let immediate: NodeLifecycleConfig = toml::from_str("on_sigterm='immediate'").unwrap();
        assert!(immediate.timeout().is_zero());
        assert_eq!(immediate.on_disconnect, keel_node::DisconnectPolicy::Rejoin);
        assert!(toml::from_str::<NodeLifecycleConfig>("on_disconnect='invalid'").is_err());
    }
}

fn storage_available(path: &std::path::Path) -> std::io::Result<(u64, u64)> {
    use std::os::{fd::AsRawFd, unix::fs::MetadataExt};

    let dir = std::fs::File::open(path)?;
    let meta = dir.metadata()?;
    if !meta.is_dir() {
        return Err(std::io::ErrorKind::NotADirectory.into());
    }
    let mut stat = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: dir owns the open fd throughout the call. Success initializes stat.
    if unsafe { libc::fstatvfs(dir.as_raw_fd(), stat.as_mut_ptr()) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: fstatvfs succeeded.
    let stat = unsafe { stat.assume_init() };
    Ok((meta.dev(), stat.f_bavail.saturating_mul(stat.f_frsize)))
}

fn storage_budget(free: &mut u64, requested: u64, reserve: u64) -> u64 {
    let available = free.saturating_sub(reserve);
    // Avoid advertising a residual slice too small for a full storage layout.
    let bytes = if available < requested {
        available / (1 << 30) * (1 << 30)
    } else {
        requested
    };
    *free -= bytes;
    bytes
}

#[cfg(test)]
mod storage_tests {
    use super::*;

    #[test]
    fn reserve_is_shared_by_volumes_on_the_same_filesystem() {
        const GIB: u64 = 1 << 30;
        let mut free = 185 * GIB + 1;
        assert_eq!(storage_budget(&mut free, 54 * GIB, 100 * GIB), 54 * GIB);
        assert_eq!(storage_budget(&mut free, 54 * GIB, 100 * GIB), 31 * GIB);
        assert_eq!(storage_budget(&mut free, GIB, 100 * GIB), 0);
        assert_eq!(free, 100 * GIB + 1);
        assert_eq!(storage_budget(&mut free, GIB, 200 * GIB), 0);
        assert!(storage_available(std::path::Path::new(".")).is_ok());
    }
}
