//! Process arguments and pool sizing for the vllm.keel backend.
use keel_engine::{DefaultPolicy, KvBacking, KvPoolSpec};
use keel_engine_protocol::{OpenError, SpawnConfig};
use keel_router::{ReplicaRole, TierId};
use keel_serving::{Deployment, ReplicaPlan};
use std::{
    path::{Path, PathBuf},
    time::Duration,
};

const DEFAULT_SLAVE_STARTUP_TIMEOUT: Duration = Duration::from_secs(600);
const DEFAULT_DRY_RUN_KV_BYTES: u64 = 64 << 20;

#[derive(Debug, Clone)]
pub struct LaunchConfig {
    pub python_bin: PathBuf,
    pub vllm_keel_dir: PathBuf,
    pub model_path: PathBuf,
    pub model_id: Option<String>,
    pub role: ReplicaRole,
    pub tier: Option<TierId>,
    pub ep_name: String,
    /// Tensor-parallel degree (`> 1` appends `--tp <tp>`).
    pub tp: u32,
    pub page_tokens: u32,
    pub max_seqs: u32,
    pub max_batch_tokens: u32,
    /// Explicit KV byte budget (`None` omits `--available-kv-bytes` on GPU so `vllm.keel` probes
    /// free VRAM via `torch.cuda.mem_get_info`, while `dry_run` defaults to 64 MiB).
    pub available_kv_bytes: Option<u64>,
    pub prefill_available_kv_bytes: Option<u64>,
    pub decode_available_kv_bytes: Option<u64>,
    pub handoff_slots: u32,
    /// `0` auto-computes the largest safe slot count from available KV bytes.
    pub every_page_slots: u32,
    pub dry_run: bool,
    /// Disable drafting (`--no-draft`).
    pub no_draft: bool,
    /// Speculative draft width passed to `DefaultPolicy` (forced `0` when `no_draft` is true).
    pub spec_width: u16,
    /// Optional batch-adaptive speculative width tiers `(max_batch_size, width)` passed to
    /// `DefaultPolicy` (ignored when `no_draft` is true).
    pub adaptive_spec_widths: Vec<(usize, u16)>,
    /// Optional `CUDA_VISIBLE_DEVICES` environment override for the spawned slave process.
    pub cuda_visible_devices: Option<String>,
    /// Optional OS CPU affinity mask applied to the spawned slave process in `pre_exec`.
    pub cpu_affinity: Option<Vec<usize>>,
    /// Optional per-rank Linux cpulist strings exported via `KEEL_RANK_CPUSETS` (`;` separated).
    pub rank_cpusets: Vec<String>,
    /// KV pool backing (`None` selects `SharedHost` for `dry_run` and `CudaDevice` for GPU).
    pub kv_backing: Option<KvBacking>,
    /// Expected idle GPU utilization ratio relative to peak power in `(0.0, 1.0]`
    /// (`None` or `Some(0.0)` disables in-process GPU keepalive).
    pub idle_gpu_utilization: Option<f64>,
    pub prefill_chunk: u32,
    pub prefill_coalesce_ms: u32,
    pub max_prefill_late_rows: u32,
    pub lookahead: bool,
    /// Timeout waiting for slave process weight loading and `Hello` handshake.
    pub startup_timeout: Duration,
}

impl Default for LaunchConfig {
    fn default() -> Self {
        Self {
            python_bin: PathBuf::from("python3"),
            vllm_keel_dir: PathBuf::from("."),
            model_path: PathBuf::new(),
            model_id: None,
            role: ReplicaRole::Prefill,
            tier: None,
            ep_name: "p0".into(),
            tp: 1,
            page_tokens: 64,
            max_seqs: 16,
            max_batch_tokens: 4096,
            available_kv_bytes: None,
            prefill_available_kv_bytes: None,
            decode_available_kv_bytes: None,
            handoff_slots: 16,
            every_page_slots: 0,
            dry_run: false,
            no_draft: false,
            spec_width: 0,
            adaptive_spec_widths: Vec::new(),
            cuda_visible_devices: None,
            cpu_affinity: None,
            rank_cpusets: Vec::new(),
            kv_backing: None,
            idle_gpu_utilization: None,
            prefill_chunk: 0,
            prefill_coalesce_ms: 2,
            max_prefill_late_rows: keel_engine::sched::DEFAULT_MAX_PREFILL_LATE_ROWS,
            lookahead: true,
            startup_timeout: DEFAULT_SLAVE_STARTUP_TIMEOUT,
        }
    }
}

impl LaunchConfig {
    pub fn from_plan<D: Deployment>(p: &ReplicaPlan<D>, python: &Path, repo: &Path) -> Self {
        Self {
            python_bin: python.to_owned(),
            vllm_keel_dir: repo.to_owned(),
            model_path: p.checkpoint.clone(),
            model_id: Some(p.model_id.clone()),
            role: p.role,
            tier: p.tier.clone(),
            ep_name: p.ep_name.clone(),
            tp: p.execution.group.parallelism.tp,
            page_tokens: p.page_tokens,
            max_seqs: p.max_seqs,
            max_batch_tokens: p.max_batch_tokens,
            available_kv_bytes: p.available_kv_bytes,
            prefill_available_kv_bytes: p.prefill_available_kv_bytes,
            decode_available_kv_bytes: p.decode_available_kv_bytes,
            handoff_slots: p.handoff_slots,
            every_page_slots: 0,
            dry_run: p.dry_run,
            no_draft: p.no_draft,
            spec_width: p.spec_width,
            adaptive_spec_widths: p.adaptive_spec_widths.clone(),
            cuda_visible_devices: (!p.devices.is_empty()).then(|| p.devices.join(",")),
            cpu_affinity: p.cpu_affinity.clone(),
            rank_cpusets: p.rank_cpusets.clone(),
            kv_backing: p.kv_backing.clone(),
            idle_gpu_utilization: p.idle_gpu_utilization,
            prefill_chunk: p.prefill_chunk,
            prefill_coalesce_ms: p.assigned_extra.prefill_coalesce_ms,
            max_prefill_late_rows: p.assigned_extra.max_prefill_late_rows,
            lookahead: p.lookahead,
            startup_timeout: p.startup_timeout,
        }
    }

    pub fn batch_settings(&self) -> keel_node::launch::BatchSettings<'_> {
        keel_node::launch::BatchSettings::new(
            self.prefill_chunk,
            self.lookahead,
            self.no_draft,
            self.spec_width,
            &self.adaptive_spec_widths,
        )
    }
    pub fn max_configured_spec_width(&self) -> u16 {
        self.batch_settings().schedule.max_width()
    }
    pub fn batch_policy(&self) -> DefaultPolicy {
        DefaultPolicy {
            prefill_coalesce_window: std::time::Duration::from_millis(u64::from(
                self.prefill_coalesce_ms,
            )),
            max_prefill_late_rows: self.max_prefill_late_rows,
            ..self.batch_settings().policy()
        }
    }

    pub fn pool_spec(&self) -> KvPoolSpec {
        let backing = self.kv_backing.clone().unwrap_or(if self.dry_run {
            KvBacking::SharedHost {
                numa: None,
                lock: false,
            }
        } else {
            KvBacking::CudaDevice {
                gpu_direct_rdma: false,
            }
        });

        KvPoolSpec {
            prefill_available_kv_bytes: None,
            decode_available_kv_bytes: None,
            elastic_base_slots: None,
            every_page_slots: self.every_page_slots,
            memory: keel_engine::MemoryPolicy {
                kv_cap: self.available_kv_bytes,
                ..Default::default()
            },
            boundary_slots: 0,
            handoff_slots: self.handoff_slots,
            align: 64,
            backing,
            next_pool: None,
        }
    }

    /// Additional flags, context limits and model-specific environment variables
    /// can be set on the returned configuration before spawning the process.
    pub fn spawn_config(
        &self,
        model_impl: &str,
        capture_frontier: bool,
    ) -> Result<SpawnConfig, OpenError> {
        if self.tp == 0 || self.page_tokens == 0 || self.max_seqs == 0 || self.max_batch_tokens == 0
        {
            return Err(OpenError::Invalid(
                "tp, page_tokens, max_seqs and max_batch_tokens must be positive".into(),
            ));
        }
        if self.role.reserves_handoff_per_sequence(capture_frontier)
            && self.handoff_slots < self.max_seqs
        {
            return Err(OpenError::Invalid(
                "handoff_slots must be >= max_seqs for prefill or frontier capture".into(),
            ));
        }
        self.batch_settings()
            .schedule
            .validate(self.max_batch_tokens)
            .map_err(OpenError::Invalid)?;
        if model_impl.trim().is_empty() {
            return Err(OpenError::Invalid("missing model implementation".into()));
        }
        let mut spawn_cfg = SpawnConfig::new(&self.python_bin);
        let startup_timeout = if self.startup_timeout.is_zero() {
            DEFAULT_SLAVE_STARTUP_TIMEOUT
        } else {
            self.startup_timeout
        };
        spawn_cfg.client.prepare_timeout = startup_timeout;
        spawn_cfg.client.startup_timeout = startup_timeout;
        spawn_cfg.args.push("-m".into());
        spawn_cfg.args.push("vllm.keel".into());
        spawn_cfg.args.push("--model-impl".into());
        spawn_cfg.args.push(model_impl.into());
        spawn_cfg.args.push("--model-path".into());
        spawn_cfg
            .args
            .push(self.model_path.to_string_lossy().into_owned());
        if let Some(ref model_id) = self.model_id {
            spawn_cfg.args.push("--model-id".into());
            spawn_cfg.args.push(model_id.clone());
        }
        if self.tp > 1 {
            spawn_cfg.args.push("--tp".into());
            spawn_cfg.args.push(self.tp.to_string());
        }
        spawn_cfg.args.push("--page-tokens".into());
        spawn_cfg.args.push(self.page_tokens.to_string());
        spawn_cfg.args.push("--max-seqs".into());
        spawn_cfg.args.push(self.max_seqs.to_string());
        spawn_cfg.args.push("--max-batch-tokens".into());
        spawn_cfg.args.push(self.max_batch_tokens.to_string());
        let effective_kv_bytes = self
            .available_kv_bytes
            .or_else(|| self.dry_run.then_some(DEFAULT_DRY_RUN_KV_BYTES));
        if let Some(bytes) = effective_kv_bytes {
            spawn_cfg.args.push("--available-kv-bytes".into());
            spawn_cfg.args.push(bytes.to_string());
        }
        if self.no_draft {
            spawn_cfg.args.push("--no-draft".into());
        }
        keel_serving::process::apply_placement(
            &mut spawn_cfg,
            self.cpu_affinity.as_deref(),
            &self.rank_cpusets,
            self.cuda_visible_devices.as_deref(),
        );
        crate::custom::config::validate_idle_gpu_utilization(
            "idle_gpu_utilization",
            self.idle_gpu_utilization,
        )
        .map_err(OpenError::Invalid)?;
        if let Some(util) = self.idle_gpu_utilization.filter(|v| *v > 0.0) {
            spawn_cfg.args.push("--idle-gpu-utilization".into());
            spawn_cfg.args.push(util.to_string());
        }
        if self.dry_run {
            spawn_cfg.args.push("--dry-run".into());
        }

        let pythonpath = match std::env::var_os("PYTHONPATH") {
            Some(existing) if !existing.is_empty() => format!(
                "{}:{}",
                self.vllm_keel_dir.to_string_lossy(),
                existing.to_string_lossy()
            ),
            _ => self.vllm_keel_dir.to_string_lossy().into_owned(),
        };
        spawn_cfg.env.push(("PYTHONPATH".into(), pythonpath));
        Ok(spawn_cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn host_decode_uses_adapter_identity_and_explicit_placement() {
        let cfg = LaunchConfig {
            role: ReplicaRole::Decode,
            model_id: Some("local-chat".into()),
            handoff_slots: 0,
            dry_run: true,
            no_draft: true,
            spec_width: 2,
            cpu_affinity: Some(vec![1, 2]),
            rank_cpusets: vec!["1".into(), "2".into()],
            tp: 2,
            ..Default::default()
        };
        let spawn = cfg.spawn_config("example", false).unwrap();
        assert!(
            spawn
                .args
                .windows(2)
                .any(|p| p == ["--model-impl", "example"])
        );
        assert!(
            spawn
                .args
                .windows(2)
                .any(|p| p == ["--model-id", "local-chat"])
        );
        assert!(
            spawn
                .env
                .contains(&("KEEL_RANK_CPUSETS".into(), "1;2".into()))
        );
        assert_eq!(spawn.cpu_affinity, cfg.cpu_affinity);
        assert_eq!(cfg.batch_policy().spec_width, 0);
        assert!(matches!(
            cfg.pool_spec().backing,
            KvBacking::SharedHost { .. }
        ));
    }
}
