//! Normalize model deployment inputs before starting any slave in a replica group.

use std::os::unix::net::UnixStream;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use keel_engine::{
    DefaultPolicy, EngineSession, KvBacking, KvPoolSpec, Layouts, MediaPort, ReplicaConfig,
    VisionBatchPolicy,
};
use keel_engine_mock::{MockConfig, run_slave_conn};
use keel_engine_protocol::{ClientConfig, EngineClient, SlaveConn};
use keel_node::{ManagedReplicaSpec, ReplicaGroup};
use keel_router::{AssignedReplicaSpec, NodeAssignment, ReplicaRole, TierId};
use keel_transport::Fabric;

use super::{
    BackendOptions, Deployment, KvBackingMode, NodeRole, StandaloneConfig, assign_cuda_devices,
};
use crate::config::{
    AssignedModelConfig, AssignedReplicaExtra, NodeHardwareConfig, resolve_idle_gpu_utilization,
    validate_idle_gpu_utilization,
};

/// One validated replica, normalized from either CLI flags or an assignment.
#[derive(Clone)]
pub struct ReplicaPlan<D: Deployment> {
    pub backend: BackendOptions<D>,
    pub speculation: Option<keel_engine::SpeculationOptions>,
    pub checkpoint: std::path::PathBuf,
    pub model_id: String,
    pub role: ReplicaRole,
    pub tier: Option<TierId>,
    pub ep_name: String,
    pub execution: keel_router::MemberAssignment,
    pub devices: Vec<String>,
    pub page_tokens: u32,
    pub max_seqs: u32,
    pub max_batch_tokens: u32,
    pub available_kv_bytes: Option<u64>,
    pub prefill_available_kv_bytes: Option<u64>,
    pub decode_available_kv_bytes: Option<u64>,
    pub handoff_slots: u32,
    pub enable_vision: bool,
    pub vision: VisionBatchPolicy,
    pub media_buffer_bytes: usize,
    pub dry_run: bool,
    pub mock: bool,
    pub no_draft: bool,
    pub spec_width: u16,
    pub adaptive_spec_widths: Vec<(usize, u16)>,
    pub kv_backing: Option<KvBacking>,
    /// Effective expected idle GPU utilization ratio in `(0.0, 1.0]`, or `None` if disabled.
    pub idle_gpu_utilization: Option<f64>,
    /// Node-local hardware override preserved for role-restart plan reconstruction.
    pub hardware_idle_gpu_utilization: Option<f64>,
    /// Cluster-wide model default preserved for role-restart plan reconstruction.
    pub model_idle_gpu_utilization: Option<f64>,
    pub prefill_chunk: u32,
    pub lookahead: bool,
    pub reusable_frontier: bool,
    pub startup_timeout: Duration,
    /// Optional OS CPU affinity mask applied in `pre_exec` to the spawned engine process.
    pub cpu_affinity: Option<Vec<usize>>,
    /// Optional per-rank Linux cpulist strings exported via `KEEL_RANK_CPUSETS`.
    pub rank_cpusets: Vec<String>,
    /// Effective node-level GPUDirect RDMA availability for role-restart plan reconstruction.
    pub hardware_gpudirect: bool,
    /// Normalized base per-replica template used as fallback when restarting without an override.
    pub assigned_extra: AssignedReplicaExtra<D>,
}

impl<D: Deployment> ReplicaPlan<D> {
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
                self.assigned_extra.prefill_coalesce_ms,
            )),
            max_prefill_late_rows: self.assigned_extra.max_prefill_late_rows,
            ..self.batch_settings().policy()
        }
    }
}
struct LaunchContext<'a, D: Deployment> {
    hardware: &'a D::Hardware,
    options: &'a D::ModelOptions,
    checkpoint: &'a Path,
    model: &'a str,
    mock: bool,
    dry_run: bool,
    page_tokens: u32,
    media_bytes: usize,
    reusable_frontier: bool,
    timeout: Duration,
    hardware_idle_gpu_utilization: Option<f64>,
    model_idle_gpu_utilization: Option<f64>,
}

impl<D: Deployment> LaunchContext<'_, D> {
    fn plan(
        &self,
        rep: &AssignedReplicaSpec,
        extra: &AssignedReplicaExtra<D>,
        hardware_gpudirect: bool,
    ) -> Result<ReplicaPlan<D>, String> {
        if self.mock && self.dry_run {
            return Err("mock and dry_run are mutually exclusive".into());
        }
        rep.execution.validate()?;
        if self.timeout.is_zero()
            || std::time::Instant::now()
                .checked_add(self.timeout)
                .is_none()
        {
            return Err("invalid engine startup timeout".into());
        }
        if rep.execution.group.parallelism.tp == 0
            || extra.max_seqs == 0
            || extra.max_batch_tokens == 0
            || self.page_tokens == 0
        {
            return Err(format!(
                "{}: tp, page_tokens, max_seqs and max_batch_tokens must be positive",
                rep.ep_name
            ));
        }
        if rep.role.can_decode() != rep.tier.is_some()
            || rep
                .tier
                .as_ref()
                .is_some_and(|t| t.as_str().trim().is_empty())
        {
            return Err(format!(
                "{}: decode and hybrid require a tier and prefill takes none",
                rep.ep_name
            ));
        }
        if rep
            .role
            .reserves_handoff_per_sequence(self.reusable_frontier)
            && extra.handoff_slots < extra.max_seqs
        {
            return Err(format!(
                "{}: handoff_slots ({}) must be >= max_seqs ({})",
                rep.ep_name, extra.handoff_slots, extra.max_seqs
            ));
        }
        if !extra.no_draft {
            keel_scheduling::validate_spec_widths(
                extra.spec_width,
                &extra.adaptive_spec_widths,
                extra.max_batch_tokens,
            )
            .map_err(|e| format!("{}: {e}", rep.ep_name))?;
        }
        let kv_backing = match extra.kv_backing.trim().to_ascii_lowercase().as_str() {
            "" | "auto" if extra.gpu_direct_rdma && !self.dry_run => Some(KvBacking::CudaDevice {
                gpu_direct_rdma: true,
            }),
            "" | "auto" => None,
            "host" => Some(KvBacking::SharedHost {
                numa: None,
                lock: false,
            }),
            "cuda" => Some(KvBacking::CudaDevice {
                gpu_direct_rdma: extra.gpu_direct_rdma,
            }),
            other => {
                return Err(format!(
                    "invalid kv_backing '{other}' (expected auto, host or cuda)"
                ));
            }
        };

        if !D::uses_cuda(self.options)
            && (matches!(kv_backing, Some(KvBacking::CudaDevice { .. }))
                || extra.gpu_direct_rdma
                || !rep.execution.local_plan()?.devices.is_empty())
        {
            return Err(format!(
                "{}: host-only backend cannot use CUDA devices or GPUDirect",
                rep.ep_name
            ));
        }
        validate_idle_gpu_utilization(
            &format!("{}: hardware.idle_gpu_utilization", rep.ep_name),
            self.hardware_idle_gpu_utilization,
        )?;
        validate_idle_gpu_utilization(
            &format!("{}: model.idle_gpu_utilization", rep.ep_name),
            self.model_idle_gpu_utilization,
        )?;
        validate_idle_gpu_utilization(
            &format!("{}: role.idle_gpu_utilization", rep.ep_name),
            extra.idle_gpu_utilization,
        )?;
        let idle_gpu_utilization = resolve_idle_gpu_utilization(
            self.hardware_idle_gpu_utilization,
            extra.idle_gpu_utilization,
            self.model_idle_gpu_utilization,
        );
        let plan = ReplicaPlan::<D> {
            speculation: None,
            backend: BackendOptions {
                hardware: self.hardware.clone(),
                model: self.options.clone(),
                replica: extra.backend.clone(),
            },
            vision: extra.vision_batch.policy()?,
            checkpoint: self.checkpoint.into(),
            model_id: self.model.into(),
            mock: self.mock,
            devices: rep.execution.local_plan()?.devices.clone(),
            role: rep.role,
            tier: rep.tier.clone(),
            ep_name: rep.ep_name.clone(),
            execution: rep.execution.clone(),
            page_tokens: self.page_tokens,
            max_seqs: extra.max_seqs,
            max_batch_tokens: extra.max_batch_tokens,
            available_kv_bytes: extra.available_kv_bytes,
            prefill_available_kv_bytes: extra.prefill_available_kv_bytes,
            decode_available_kv_bytes: extra.decode_available_kv_bytes,
            handoff_slots: extra.handoff_slots,
            enable_vision: extra.enable_vision && rep.role.can_prefill(),
            media_buffer_bytes: self.media_bytes,
            dry_run: self.dry_run,
            no_draft: extra.no_draft,
            spec_width: extra.spec_width,
            adaptive_spec_widths: extra.adaptive_spec_widths.clone(),
            kv_backing,
            idle_gpu_utilization,
            hardware_idle_gpu_utilization: self.hardware_idle_gpu_utilization,
            model_idle_gpu_utilization: self.model_idle_gpu_utilization,
            prefill_chunk: extra.prefill_chunk,
            lookahead: extra.lookahead,
            reusable_frontier: self.reusable_frontier,
            startup_timeout: self.timeout,
            cpu_affinity: None,
            rank_cpusets: Vec::new(),
            hardware_gpudirect,
            assigned_extra: extra.clone(),
        };
        Ok(plan)
    }
}
pub(super) fn managed_plans<D: Deployment>(
    hardware: &NodeHardwareConfig<D>,
    model: &AssignedModelConfig<D>,
    checkpoint: &Path,
    assignment: &NodeAssignment,
) -> Result<Vec<ReplicaPlan<D>>, String> {
    let ctx = LaunchContext::<D> {
        checkpoint,
        model: &model.model_id,
        hardware: &hardware.backend,
        options: &model.backend,
        mock: model.mock,
        dry_run: model.dry_run,
        page_tokens: model.page_tokens,
        media_bytes: model.media_buffer_bytes,
        reusable_frontier: assignment.host_local_frontier_bytes > 0
            || assignment.host_pool_frontier_bytes > 0,
        timeout: Duration::from_secs(model.startup_timeout_secs),
        hardware_idle_gpu_utilization: hardware.idle_gpu_utilization,
        model_idle_gpu_utilization: model.idle_gpu_utilization,
    };
    let direct = hardware.use_gpudirect();
    assignment
        .replicas
        .iter()
        .map(|rep| {
            let mut extra = if rep.extra_config_json.trim().is_empty() {
                AssignedReplicaExtra::default()
            } else {
                serde_json::from_str(&rep.extra_config_json)
                    .map_err(|e| format!("{} extra_config_json: {e}", rep.ep_name))?
            };
            if !model.mock && !model.dry_run && D::uses_cuda(&model.backend) {
                if extra.gpu_direct_rdma
                    && (!direct || extra.kv_backing.trim().eq_ignore_ascii_case("host"))
                {
                    return Err(format!(
                        "{}: role gpu_direct_rdma requires node GPUDirect RDMA and CUDA KV backing",
                        rep.ep_name
                    ));
                }
                extra.gpu_direct_rdma = direct;
            }
            ctx.plan(rep, &extra, direct)
        })
        .collect()
}

pub(super) fn cli_plans<D: Deployment>(
    cfg: &StandaloneConfig<D>,
    checkpoint: &Path,
    role: NodeRole,
) -> Result<Vec<ReplicaPlan<D>>, String> {
    let ctx = LaunchContext::<D> {
        checkpoint,
        model: &cfg.model_id,
        hardware: &cfg.backend.hardware,
        options: &cfg.backend.model,
        mock: cfg.mock,
        dry_run: cfg.dry_run,
        page_tokens: cfg.page_tokens,
        media_bytes: cfg.media_buffer_bytes,
        reusable_frontier: cfg.host_local_frontier_bytes > 0 || cfg.host_pool_frontier_bytes > 0,
        timeout: cfg.startup_timeout,
        hardware_idle_gpu_utilization: None,
        model_idle_gpu_utilization: None,
    };
    let extra = AssignedReplicaExtra {
        max_seqs: cfg.max_seqs,
        max_batch_tokens: cfg.max_batch_tokens,
        available_kv_bytes: cfg.available_kv_bytes,
        prefill_available_kv_bytes: None,
        decode_available_kv_bytes: None,
        kv_backing: match cfg.kv_backing {
            KvBackingMode::Auto => "auto",
            KvBackingMode::Host => "host",
            KvBackingMode::Cuda => "cuda",
        }
        .into(),
        gpu_direct_rdma: cfg.gpu_direct_rdma,
        idle_gpu_utilization: cfg.idle_gpu_utilization,
        no_draft: cfg.no_draft,
        spec_width: cfg.spec_width,
        adaptive_spec_widths: cfg.adaptive_spec_widths.clone(),
        backend: cfg.backend.replica.clone(),
        prefill_chunk: cfg.prefill_chunk,
        prefill_coalesce_ms: cfg.prefill_coalesce_ms,
        max_prefill_late_rows: cfg.max_prefill_late_rows,
        lookahead: cfg.lookahead,
        enable_vision: cfg.enable_vision,
        vision_batch: Default::default(),
        handoff_slots: cfg.handoff_slots,
    };
    let groups: &[(ReplicaRole, &str)] = match role {
        NodeRole::Prefill => &[(ReplicaRole::Prefill, "p")],
        NodeRole::Decode => &[(ReplicaRole::Decode, "d")],
        NodeRole::Hybrid => &[(ReplicaRole::Hybrid, "h")],
        NodeRole::Both => &[(ReplicaRole::Prefill, "p"), (ReplicaRole::Decode, "d")],
    };
    let n = cfg.replicas.max(1) as usize;
    let total = n * groups.len();
    let mut devices = if cfg.mock || cfg.dry_run || !D::uses_cuda(&cfg.backend.model) {
        vec![Vec::new(); total]
    } else {
        assign_cuda_devices(&cfg.cuda_devices, total, cfg.tp)?
    };
    let mut result = Vec::with_capacity(total);
    for &(role, label) in groups {
        for i in 0..n {
            let target = AssignedReplicaSpec {
                role,
                execution: keel_router::MemberAssignment::local(
                    cfg.tp,
                    std::mem::take(&mut devices[result.len()]),
                ),
                tier: role
                    .can_decode()
                    .then(|| TierId::new(cfg.replica_tiers.get(i).unwrap_or(&cfg.tier))),
                ep_name: format!("{label}{i}"),
                extra_config_json: String::new(),
            };
            result.push(ctx.plan(&target, &extra, cfg.gpu_direct_rdma)?);
        }
    }
    Ok(result)
}

pub(super) fn mock_distribution<D: Deployment>(
    plan: &ReplicaPlan<D>,
) -> Result<keel_engine_mock::DistributedConfig, String> {
    let group = &plan.execution.group;
    Ok(keel_engine_mock::DistributedConfig {
        rendezvous: group
            .rendezvous
            .clone()
            .ok_or("distributed mock requires rendezvous")?,
        group: keel_engine_protocol::sha256_hex(
            &serde_json::to_vec(&(group, &plan.model_id)).map_err(|e| e.to_string())?,
        ),
        epoch: group.epoch,
        member: plan.execution.member,
        members: group.members.len() as u32,
        timeout_ms: plan.startup_timeout.as_millis().min(u64::MAX as u128) as u64,
    })
}

fn launch_mock<D: Deployment>(
    cfg: &ReplicaPlan<D>,
    fabric: &Arc<Fabric>,
    layouts: &Arc<Layouts>,
    caches: &mut keel_node::CachePartitions,
) -> Result<ManagedReplicaSpec, String> {
    let mut mock = MockConfig {
        model_id: cfg.model_id.clone(),
        ranks: cfg.execution.group.world_size() as u32,
        page_tokens: cfg.page_tokens.max(4),
        vocab_size: 1 << 20,
        sample_vocab: Some(94),
        max_seqs: cfg.max_seqs,
        max_batch_tokens: cfg.max_batch_tokens,
        max_queue_depth: 2,
        has_boundary: false,
        has_handoff: true,
        reusable_frontier: cfg.reusable_frontier,
        support_spec: cfg.max_configured_spec_width() > 0,
        ..MockConfig::default()
    };
    // The default mock has rank-specific state and declares no resharding route.
    let topology = serde_json::to_vec(&(
        &cfg.model_id,
        &cfg.execution.group.parallelism,
        mock.ranks,
        cfg.reusable_frontier,
    ))
    .map_err(|e| e.to_string())?;
    mock.cache_compat = keel_engine_protocol::sha256_hex(&topology)[..32].to_owned();
    D::configure_mock(cfg, &mut mock)?;
    mock.validate()?;
    // A failed handshake closes the other endpoint and unblocks the mock worker.
    let boundary = mock.has_boundary;
    let distributed = cfg
        .execution
        .group
        .distributed()
        .then(|| mock_distribution(cfg))
        .transpose()?;
    let (master, slave) = UnixStream::pair().map_err(|e| e.to_string())?;
    let slave = SlaveConn::from_stream(slave).map_err(|e| e.to_string())?;
    std::thread::Builder::new()
        .name(format!("mock-{}", cfg.ep_name))
        .spawn(move || {
            let result = match distributed {
                Some(group) => keel_engine_mock::run_distributed_slave(mock, slave, group),
                None => run_slave_conn(mock, slave),
            };
            if let Err(error) = result {
                eprintln!("keel mock session failed: {error}");
            }
        })
        .map_err(|e| e.to_string())?;
    let client = EngineClient::from_stream(
        master,
        ClientConfig {
            startup_timeout: cfg.startup_timeout,
            ..Default::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let spec = KvPoolSpec {
        prefill_available_kv_bytes: None,
        decode_available_kv_bytes: None,
        elastic_base_slots: None,
        // Cover the mock's initial decode reservation, a full grow grant
        // and a short prompt for every sequence in the advertised batch.
        every_page_slots: 64.max(cfg.max_seqs.saturating_mul(24)),
        memory: Default::default(),
        boundary_slots: if boundary { 64 } else { 0 },
        handoff_slots: cfg.handoff_slots.max(4),
        align: 64,
        backing: KvBacking::default(),
        next_pool: None,
    };

    let plan = spec
        .select_plan(
            client.offer(),
            keel_engine_protocol::SchedulerOwner::Step,
            keel_engine::RestartMode::Disabled,
            layouts,
        )
        .map_err(|e| e.to_string())?;
    let driver = keel_engine::SessionDriver::select(client, plan).map_err(|e| e.to_string())?;
    let cache = caches.resolve(driver.capabilities());
    let session = EngineSession::bind_selected(driver, fabric, layouts, Some(cache), &spec, &[])
        .map_err(|e| e.to_string())?;
    let target = keel_node::launch::ReplicaTarget {
        role: cfg.role,
        tier: cfg.tier.as_ref(),
        ep_name: &cfg.ep_name,
    };
    let (mut spec, _) = target
        .assemble(
            session,
            fabric,
            layouts,
            DefaultPolicy {
                lookahead: false,
                ..cfg.batch_policy()
            },
            ReplicaConfig {
                decode_pages: 4,
                grant_pages: 16,
                grow_watermark: 1,
                next_pool: None,
            },
            |builder| D::compose_mock(cfg, builder).map_err(keel_engine::ReplicaError::Aux),
        )
        .map_err(|e| e.to_string())?;
    if let Some(value) = std::env::var_os("KEEL_MOCK_COMPLETION_DELAY_US") {
        let micros = value
            .to_str()
            .and_then(|s| s.parse::<u32>().ok())
            .ok_or("KEEL_MOCK_COMPLETION_DELAY_US must be an unsigned integer")?;
        keel_engine_mock::MockScenario {
            completion_delay: std::time::Duration::from_micros(micros.into()),
            ..Default::default()
        }
        .apply(
            spec.replica
                .engine_client_mut()
                .ok_or("mock engine not attached")?,
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(spec)
}

fn rebuild_target_plan<D: Deployment>(
    base: &ReplicaPlan<D>,
    role: ReplicaRole,
    tier: Option<&TierId>,
    extra_json: Option<&str>,
    enforce_handoff_invariance: bool,
) -> Result<ReplicaPlan<D>, String> {
    let mut extra: AssignedReplicaExtra<D> = match extra_json {
        Some(raw) if !raw.trim().is_empty() => serde_json::from_str(raw)
            .map_err(|e| format!("{} role restart extra_config_json: {e}", base.ep_name))?,
        _ => base.assigned_extra.clone(),
    };
    if !base.mock && !base.dry_run && D::uses_cuda(&base.backend.model) {
        if extra.gpu_direct_rdma
            && (!base.hardware_gpudirect || extra.kv_backing.trim().eq_ignore_ascii_case("host"))
        {
            return Err(format!(
                "{}: role gpu_direct_rdma requires node GPUDirect RDMA and CUDA KV backing",
                base.ep_name
            ));
        }
        extra.gpu_direct_rdma = base.hardware_gpudirect;
    }
    let ctx = LaunchContext::<D> {
        hardware: &base.backend.hardware,
        options: &base.backend.model,
        checkpoint: &base.checkpoint,
        model: &base.model_id,
        mock: base.mock,
        dry_run: base.dry_run,
        page_tokens: base.page_tokens,
        media_bytes: base.media_buffer_bytes,
        reusable_frontier: base.reusable_frontier,
        timeout: base.startup_timeout,
        hardware_idle_gpu_utilization: base.hardware_idle_gpu_utilization,
        model_idle_gpu_utilization: base.model_idle_gpu_utilization,
    };
    let target_spec = AssignedReplicaSpec {
        role,
        tier: tier.cloned(),
        execution: base.execution.clone(),
        ep_name: base.ep_name.clone(),
        extra_config_json: String::new(),
    };
    let mut target_plan = ctx.plan(&target_spec, &extra, base.hardware_gpudirect)?;
    if enforce_handoff_invariance && target_plan.handoff_slots != base.handoff_slots {
        return Err(format!(
            "{}: restart cannot resize retained handoff slots",
            base.ep_name
        ));
    }
    target_plan.speculation = base.speculation;
    target_plan.cpu_affinity = base.cpu_affinity.clone();
    target_plan.rank_cpusets = base.rank_cpusets.clone();
    D::validate_plan(&target_plan)?;
    Ok(target_plan)
}

fn configure_replica<D: Deployment>(
    spec: &mut ManagedReplicaSpec,
    plan: &ReplicaPlan<D>,
    fabric: &Arc<Fabric>,
    layouts: &Arc<Layouts>,
) {
    if let Some(options) = plan.speculation {
        spec.replica.set_speculation(options);
    }
    if let Some(media) = spec.replica.port_mut::<dyn MediaPort>() {
        media.set_batch_policy(plan.vision);
    }
    if plan.execution.group.distributed() {
        // A local rebuild cannot renew remote rank bindings.
        return;
    }
    attach_cold_rebuilder(spec, plan, fabric, layouts);
    if plan.mock || !D::SUPPORTS_ROLE_RESTART || !spec.replica.can_restart() {
        return;
    }
    let previous = spec
        .replica
        .engine_client_mut()
        .and_then(|client| client.supervised_config())
        .cloned();
    let base = plan.clone();
    let rebuilder: keel_node::RoleRestartRebuilder = Arc::new(move |role, tier, extra_json| {
        let target_plan = rebuild_target_plan(&base, role, tier, extra_json, true)?;
        match D::role_restart_plan(&target_plan, previous.as_ref())? {
            Some(restart_plan) => Ok(restart_plan),
            None => Err(format!(
                "{}: deployment backend does not support template role restart",
                base.ep_name
            )),
        }
    });
    spec.role_rebuilder = Some(rebuilder);
}

fn attach_cold_rebuilder<D: Deployment>(
    spec: &mut ManagedReplicaSpec,
    plan: &ReplicaPlan<D>,
    fabric: &Arc<Fabric>,
    layouts: &Arc<Layouts>,
) {
    let base = plan.clone();
    let fabric = fabric.clone();
    let layouts = layouts.clone();
    let rebuilder: keel_node::ReplicaColdRebuilder = Arc::new(move |role, tier, extra_json| {
        let target_plan = rebuild_target_plan(&base, role, tier, extra_json, false)?;
        let mut caches = keel_node::CachePartitions::default();
        let mut rebuilt = if target_plan.mock {
            launch_mock(&target_plan, &fabric, &layouts, &mut caches)?
        } else {
            D::launch(&target_plan, &fabric, &layouts, &mut caches)?
        };
        if rebuilt.ep_name != target_plan.ep_name
            || rebuilt.role != target_plan.role
            || rebuilt.tier != target_plan.tier
            || !caches.owns(&rebuilt)
        {
            rebuilt.replica.shutdown(false);
            return Err(
                "replacement endpoint, role, tier or cache binding does not match the plan".into(),
            );
        }
        if let Some(options) = target_plan.speculation {
            rebuilt.replica.set_speculation(options);
        }
        if let Some(media) = rebuilt.replica.port_mut::<dyn MediaPort>() {
            media.set_batch_policy(target_plan.vision);
        }
        Ok((rebuilt.replica, rebuilt.slots_per_kind))
    });
    spec.cold_rebuilder = Some(rebuilder);
}

/// Adapters can finish binds out of order. Validate the entire assignment
/// before attaching per-endpoint restart state and publishing the group.
fn configure_group<D: Deployment>(
    mut group: ReplicaGroup,
    plans: &[ReplicaPlan<D>],
    fabric: &Arc<Fabric>,
    layouts: &Arc<Layouts>,
) -> Result<ReplicaGroup, String> {
    let order: std::collections::HashMap<_, _> = plans
        .iter()
        .enumerate()
        .map(|(index, plan)| (plan.ep_name.as_str(), index))
        .collect();
    group
        .specs
        .sort_unstable_by_key(|spec| order.get(spec.ep_name.as_str()).copied());
    if group.specs.len() != plans.len()
        || order.len() != plans.len()
        || group.specs.iter().zip(plans).any(|(spec, plan)| {
            spec.ep_name != plan.ep_name
                || spec.role != plan.role
                || spec.tier != plan.tier
                || !group.caches.owns(spec)
        })
    {
        for spec in group.specs.iter_mut().rev() {
            spec.replica.shutdown(false);
        }
        return Err(
            "launched endpoints, roles, tiers or cache bindings do not match the replica plans"
                .into(),
        );
    }
    for (spec, plan) in group.specs.iter_mut().zip(plans) {
        configure_replica(spec, plan, fabric, layouts);
    }
    Ok(group)
}

/// Only publish the group after every member is ready. A failure must not leave
/// a partially initialized peer running or its registered regions reachable.
pub(super) fn launch_replica_set<D: Deployment>(
    plans: &[ReplicaPlan<D>],
    fabric: &Arc<Fabric>,
    layouts: &Arc<Layouts>,
    negotiated: impl FnOnce(&keel_node::CachePartitions),
) -> Result<ReplicaGroup, String> {
    if !plans.is_empty()
        && plans.iter().all(|p| !p.mock)
        && let Some(group) = D::launch_group_with_partitions(plans, fabric, layouts, negotiated)?
    {
        return configure_group(group, plans, fabric, layouts);
    }

    let group = ReplicaGroup::launch(
        plans,
        |p| &p.ep_name,
        |p, cache| {
            if p.mock {
                launch_mock(p, fabric, layouts, cache)
            } else {
                D::launch(p, fabric, layouts, cache)
            }
        },
    )?;
    configure_group(group, plans, fabric, layouts)
}

pub(super) fn launch_fleet<D: Deployment>(
    speculation: Option<keel_engine::SpeculationOptions>,
    plans: Vec<ReplicaPlan<D>>,
    fabric: &Arc<Fabric>,
    layouts: &Arc<Layouts>,
) -> Result<(Option<ReplicaGroup>, Vec<keel_node::RequestReplicaSpec>), String> {
    launch_fleet_with_partitions(speculation, plans, fabric, layouts, |_| {})
}

pub(super) fn launch_fleet_with_partitions<D: Deployment>(
    speculation: Option<keel_engine::SpeculationOptions>,
    plans: Vec<ReplicaPlan<D>>,
    fabric: &Arc<Fabric>,
    layouts: &Arc<Layouts>,
    negotiated: impl FnOnce(&keel_node::CachePartitions),
) -> Result<(Option<ReplicaGroup>, Vec<keel_node::RequestReplicaSpec>), String> {
    let mut names = std::collections::HashSet::new();
    let mut managed = Vec::new();
    let mut native = Vec::new();
    let mut plans = plans;
    for plan in &mut plans {
        plan.speculation = speculation.or(plan.speculation);
        if plan.ep_name.is_empty() || !names.insert(plan.ep_name.clone()) {
            return Err("invalid or duplicate endpoint".into());
        }
        D::validate_plan(plan)?;
    }
    for plan in plans {
        let spawn = if plan.mock {
            None
        } else {
            D::request_spawn(&plan)?
        };
        if let Some(mut cfg) = spawn {
            crate::process::apply_placement(
                &mut cfg,
                plan.cpu_affinity.as_deref(),
                &plan.rank_cpusets,
                Some(&plan.devices.join(",")),
            );
            let session = EngineSession::launch(
                cfg,
                keel_engine_protocol::SchedulerOwner::Request,
                keel_engine::RestartMode::Disabled,
                fabric,
                layouts,
                None,
                &KvPoolSpec::default(),
            )
            .map_err(|e| e.to_string())?;
            let runtime = keel_engine::RequestReplica::new(session).map_err(|e| e.to_string())?;
            native.push(keel_node::RequestReplicaSpec {
                runtime: Box::new(runtime),
                ep_name: plan.ep_name,
                role: plan.role,
                tier: plan.tier,
            });
        } else {
            managed.push(plan);
        }
    }
    let group = if managed.is_empty() {
        None
    } else {
        Some(launch_replica_set(&managed, fabric, layouts, negotiated)?)
    };
    Ok((group, native))
}

#[cfg(test)]
mod tests {
    use super::super::tests::Fixture;
    use super::*;
    type MasterConfig = crate::config::MasterConfig<Fixture>;
    type NodeHardwareConfig = crate::config::NodeHardwareConfig<Fixture>;
    type ModelSettings = AssignedModelConfig<Fixture>;

    #[test]
    fn managed_kv_limits_survive_assignment_and_role_planning() {
        use crate::config::TemplateAssigner;
        for (limits, common, base, total) in [
            (
                "prefill_available_kv_bytes='44GiB'",
                Some(44 << 30),
                44 << 30,
                44 << 30,
            ),
            (
                "decode_available_kv_bytes='62GiB'",
                Some(62 << 30),
                62 << 30,
                62 << 30,
            ),
            (
                "prefill_available_kv_bytes='44GiB'\ndecode_available_kv_bytes='62GiB'",
                None,
                44 << 30,
                62 << 30,
            ),
            (
                "available_kv_bytes='44GiB'\n[roles.decode]\navailable_kv_bytes='62GiB'",
                Some(44 << 30),
                44 << 30,
                62 << 30,
            ),
            (
                "prefill_available_kv_bytes='27136MiB'\ndecode_available_kv_bytes='37400MiB'",
                None,
                27136 << 20,
                37400 << 20,
            ),
            (
                "available_kv_bytes='27136MiB'\n[roles.decode]\navailable_kv_bytes='37400MiB'",
                Some(27136 << 20),
                27136 << 20,
                37400 << 20,
            ),
        ] {
            let cfg = MasterConfig::from_toml_str(&format!("[roles.prefill]\n{limits}")).unwrap();
            let extra = TemplateAssigner::from_master_config(&cfg)
                .assignment_extra(ReplicaRole::Prefill, cfg.roles.prefill.as_ref().unwrap());
            let assignment = NodeAssignment {
                replicas: vec![AssignedReplicaSpec {
                    role: ReplicaRole::Prefill,
                    tier: None,
                    ep_name: "p0".into(),
                    execution: keel_router::MemberAssignment::local(1, vec!["0".into()]),
                    extra_config_json: serde_json::to_string(&extra).unwrap(),
                }],
                ..Default::default()
            };
            let plans = managed_plans(
                &NodeHardwareConfig::default(),
                &ModelSettings::default(),
                Path::new("."),
                &assignment,
            )
            .unwrap();
            let target = rebuild_target_plan(
                &plans[0],
                ReplicaRole::Decode,
                Some(&TierId::new("default")),
                None,
                true,
            )
            .unwrap();
            for plan in [&plans[0], &target] {
                assert_eq!(plan.available_kv_bytes, common);
                assert_eq!(plan.prefill_available_kv_bytes, Some(base));
                assert_eq!(plan.decode_available_kv_bytes, Some(total));
            }
        }
    }

    #[test]
    fn master_rejects_invalid_limits_before_assignment() {
        for input in [
            "[model]\npage_tokens=0",
            "[model]\nstartup_timeout_secs=0",
            "[router]\nqueue_timeout_secs=9223372036854775807",
            "[roles.prefill]\nprefill_available_kv_bytes=0",
            "[roles.decode]\navailable_kv_bytes='44GiB'\nprefill_available_kv_bytes='62GiB'",
        ] {
            assert!(MasterConfig::from_toml_str(input).is_err(), "{input}");
        }
        for (tp, replicas) in [(1, u32::MAX), (65536, 65536), (2, 32769)] {
            let cfg = StandaloneConfig::<Fixture> {
                mock: true,
                tp,
                replicas,
                ..Default::default()
            };
            assert!(cfg.validate().unwrap_err().contains("local tp"));
        }
    }

    #[test]
    fn elastic_assignment_prepares_a_bounded_decode_schedule_without_changing_prefill() {
        use crate::config::TemplateAssigner;
        let mut cfg = MasterConfig::default();
        let rb = &mut cfg.router.qos.scheduling.rebalance;
        rb.enabled = true;
        rb.elastic.enabled = true;
        rb.elastic.idle_decode_order.push("fast".into());
        let mut decode = crate::config::RoleTemplateConfig::default();
        decode.adaptive_spec_widths = vec![(96, 4), (384, 3), (512, 2)];
        cfg.roles.decode = Some(decode);
        let assigner = TemplateAssigner::from_master_config(&cfg);
        let mut p = crate::config::RoleTemplateConfig::default();
        p.max_seqs = 128;
        p.max_batch_tokens = 16_384;
        p.prefill_chunk = 16_384;
        let prepared = assigner.assignment_extra(ReplicaRole::Prefill, &p);
        assert_eq!(prepared.adaptive_spec_widths, [(96, 4), (128, 3)]);
        assert_eq!(prepared.prefill_chunk, 16_384);
        assert_eq!(prepared.max_batch_tokens, 16_384);
        p.no_draft = true;
        assert!(
            assigner
                .assignment_extra(ReplicaRole::Prefill, &p)
                .adaptive_spec_widths
                .is_empty()
        );
        p.no_draft = false;
        p.spec_width = 2;
        let fixed = assigner.assignment_extra(ReplicaRole::Prefill, &p);
        assert_eq!(fixed.spec_width, 2);
        assert!(fixed.adaptive_spec_widths.is_empty());
    }

    #[test]
    fn adaptive_widths_reach_live_router_from_both_launch_paths() {
        use super::super::{
            assemble_router, build_router_policy_and_config, parse_all_in_one_subcmd,
        };
        use keel_router::wire::{RegisterNodeReq, ReplicaRegistration};

        let toml = r#"
            [roles.decode]
            adaptive_spec_widths = [[4, 3], [8, 2]]
            [[router.qos.groups]]
            tier = "default"
            [[router.qos.groups.decode.profiles]]
            tp = 1
            spec_width = 3
            max_context_tokens = 1024
            preempt_batch = 12
            [[router.qos.groups.decode.profiles]]
            tp = 1
            spec_width = 2
            max_context_tokens = 1024
            preempt_batch = 6
        "#;
        let master = MasterConfig::from_toml_str(toml).unwrap();
        let template = master.roles.decode.as_ref().unwrap();
        let assigned = AssignedReplicaExtra::from(template);
        let assignment = NodeAssignment {
            replicas: vec![AssignedReplicaSpec {
                role: ReplicaRole::Decode,
                tier: Some(TierId::new("default")),
                execution: keel_router::MemberAssignment::local(1, vec![]),
                ep_name: "d0".into(),
                extra_config_json: serde_json::to_string(&assigned).unwrap(),
            }],
            ..Default::default()
        };
        let model = ModelSettings {
            mock: true,
            ..Default::default()
        };
        let plans = managed_plans(
            &NodeHardwareConfig::default(),
            &model,
            Path::new("."),
            &assignment,
        )
        .unwrap();
        let cli = parse_all_in_one_subcmd::<Fixture>(vec![
            "--mock".into(),
            "--adaptive-spec-widths".into(),
            "4:3,8:2".into(),
        ])
        .unwrap()
        .unwrap();
        let direct = cli_plans(&cli, Path::new("."), NodeRole::Decode).unwrap();
        assert_eq!(
            direct[0].adaptive_spec_widths,
            plans[0].adaptive_spec_widths
        );
        let fabric = Fabric::new(Default::default()).unwrap();
        let layouts = Arc::new(Layouts::default());
        let options = keel_engine::SpeculationOptions {
            suffix_max_tokens: 2,
            adaptive_suffix: true,
            chain_max_members: 7,
        };
        let unsupported = keel_engine::SpeculationOptions {
            chain_max_members: 9,
            ..options
        };
        assert_eq!(
            super::launch_fleet(Some(unsupported), plans.clone(), &fabric, &layouts)
                .err()
                .unwrap(),
            "unsupported fixture chain"
        );
        let (group, native) = super::launch_fleet(Some(options), plans, &fabric, &layouts).unwrap();
        assert!(native.is_empty());
        let workers = group.unwrap();
        let w = &workers.specs[0];
        assert_eq!(w.replica.speculation(), options);
        let caps = w.replica.registration_capabilities();
        assert_eq!(caps.extensions["spec_width"], 3);
        assert_eq!(
            caps.extensions["adaptive_spec_widths"],
            serde_json::json!([[4, 3], [8, 2]])
        );
        let (policy, cfg, assembly) = build_router_policy_and_config(&cli);
        let mut r = assemble_router::<Fixture>(
            Some(&model.model_id),
            &master.router.qos,
            policy,
            cfg,
            assembly,
        )
        .unwrap();
        let reply = r
            .register_node(
                RegisterNodeReq {
                    proc_name: "adaptive".into(),
                    control_ep: "ctrl".into(),
                    link_addr: None,
                    transport_peer_addr: "loopback:adaptive".into(),
                    host_mem_bytes: 0,
                    preprocess: None,
                    host_pools: vec![],
                    frontier_pools: Vec::new(),
                    replicas: vec![ReplicaRegistration::Managed(
                        keel_router::wire::ManagedRegistration {
                            base_slots_per_kind: vec![],
                            active_slots_per_kind: vec![],
                            receipt: None,
                            role: w.role,
                            tier: w.tier.clone(),
                            ep_name: w.ep_name.clone(),
                            capabilities: caps,
                            slots_per_kind: w.slots_per_kind.clone(),
                            exports: vec![],
                        },
                    )],
                    node_id: None,
                    incarnation: Default::default(),
                    assignment_generation: 0,
                },
                None,
                None,
            )
            .unwrap();
        r.step();
        assert_eq!(
            r.resources()[&reply.replicas[0].replica_id].limits.decode,
            Some(6)
        );
    }

    #[test]
    fn invalid_adaptive_widths_fail_before_worker_start() {
        use super::super::parse_all_in_one_subcmd;
        for pairs in ["[[0,1]]", "[[4,2],[4,1]]", "[[4,2],[1,2]]", "[[4,8]]"] {
            let toml = format!("[roles.decode]\nmax_batch_tokens=8\nadaptive_spec_widths={pairs}");
            assert!(MasterConfig::from_toml_str(&toml).is_err(), "{pairs}");
        }
        for flags in [
            "--adaptive-spec-widths 4:3,8",
            "--adaptive-spec-widths 4:3,4:1",
            "--spec-width 2 --adaptive-spec-widths 4:3",
        ] {
            let args = flags.split_whitespace().map(str::to_owned).collect();
            assert!(parse_all_in_one_subcmd::<Fixture>(args).is_err(), "{flags}");
        }
    }

    #[test]
    fn managed_cuda_kv_uses_the_node_rdma_setting() {
        let mut hw = NodeHardwareConfig {
            cuda_devices: vec!["0".into()],
            rdma_nics: vec!["mlx5_0".into()],
            ..Default::default()
        };
        let mut assignment = NodeAssignment {
            replicas: vec![AssignedReplicaSpec {
                role: ReplicaRole::Prefill,
                tier: None,
                ep_name: "p0".into(),
                execution: keel_router::MemberAssignment::local(1, hw.cuda_devices.clone()),
                extra_config_json: String::new(),
            }],
            ..Default::default()
        };
        let model = ModelSettings::default();
        let plans = managed_plans(&hw, &model, Path::new("."), &assignment).unwrap();
        assert!(matches!(
            plans[0].kv_backing,
            Some(KvBacking::CudaDevice {
                gpu_direct_rdma: true
            })
        ));
        hw.gpu_direct_rdma = Some(false);
        assignment.replicas[0].extra_config_json = r#"{"gpu_direct_rdma":true}"#.into();
        assert!(managed_plans(&hw, &model, Path::new("."), &assignment).is_err());
        assignment.replicas[0].extra_config_json = r#"{"kv_backing":"host"}"#.into();
        let plans = managed_plans(&hw, &model, Path::new("."), &assignment).unwrap();
        assert!(matches!(
            plans[0].kv_backing,
            Some(KvBacking::SharedHost { .. })
        ));
    }

    #[test]
    fn resolved_handoff_capacity_distinguishes_decode_and_frontier_consumers() {
        let hw = NodeHardwareConfig::default();
        let model = ModelSettings {
            mock: true,
            ..Default::default()
        };
        for (role, frontier, valid) in [
            (ReplicaRole::Decode, true, true),
            (ReplicaRole::Prefill, false, false),
            (ReplicaRole::Hybrid, false, true),
            (ReplicaRole::Hybrid, true, false),
        ] {
            let assignment = NodeAssignment {
                host_pool_frontier_bytes: u64::from(frontier),
                replicas: vec![AssignedReplicaSpec {
                    role,
                    tier: role.can_decode().then(|| TierId::new("default")),
                    ep_name: "test".into(),
                    execution: keel_router::MemberAssignment::local(1, vec![]),
                    extra_config_json: r#"{"max_seqs":32,"handoff_slots":16}"#.into(),
                }],
                ..Default::default()
            };
            let result = managed_plans(&hw, &model, Path::new("."), &assignment);
            assert_eq!(result.is_ok(), valid, "{role:?} frontier={frontier}");
        }
    }

    #[test]
    fn invalid_assignment_is_rejected_before_initializing_any_replica() {
        let rep = AssignedReplicaSpec {
            role: ReplicaRole::Hybrid,
            tier: Some(TierId::new("fast")),
            ep_name: "h0".into(),
            execution: keel_router::MemberAssignment::local(4, vec![]),
            extra_config_json: String::new(),
        };
        let mut bad = rep.clone();
        bad.ep_name = "h1".into();
        bad.extra_config_json = r#"{"vision_batch":{"target_images":8,"max_images":4}}"#.into();
        let hw = NodeHardwareConfig::default();
        let model = ModelSettings {
            mock: true,
            ..Default::default()
        };
        let mut assignment = NodeAssignment {
            replicas: vec![rep, bad],
            ..Default::default()
        };
        assert!(managed_plans(&hw, &model, Path::new("."), &assignment).is_err());
        assignment.replicas[1].extra_config_json =
            r#"{"enable_vision":true,"vision_batch":{"target_images":8,"max_images":8}}"#.into();
        let plans = managed_plans(&hw, &model, Path::new("."), &assignment).unwrap();
        assert_eq!(plans[1].vision.target_images, 8);
        assert!(plans[1].enable_vision);
    }

    #[test]
    fn group_configuration_matches_endpoints_and_rolls_back_bad_roles() {
        let cfg = StandaloneConfig::<Fixture> {
            mock: true,
            ..Default::default()
        };
        let plans = cli_plans(&cfg, Path::new("."), NodeRole::Both).unwrap();
        let fabric = Fabric::new(Default::default()).unwrap();
        let layouts = Arc::new(Layouts::default());
        let mut group = launch_replica_set(&plans, &fabric, &layouts, |_| {}).unwrap();
        group.specs.reverse();
        let mut group = configure_group(group, &plans, &fabric, &layouts).unwrap();
        assert_eq!(group.specs[0].ep_name, plans[0].ep_name);
        let ids: Vec<_> = group
            .specs
            .iter()
            .flat_map(|spec| spec.replica.kv_pool().workspace().regions.iter().copied())
            .collect();
        group.specs[0].role = ReplicaRole::Hybrid;
        assert!(configure_group(group, &plans, &fabric, &layouts).is_err());
        assert!(ids.iter().all(|id| layouts.ranks(*id).is_none()));
    }

    #[test]
    fn group_failure_rolls_back_previously_attached_workspaces() {
        let cfg = StandaloneConfig::<Fixture> {
            mock: true,
            ..Default::default()
        };
        let mut plans = cli_plans(&cfg, Path::new("."), NodeRole::Both).unwrap();
        let fabric = Fabric::new(Default::default()).unwrap();
        let layouts = Arc::new(Layouts::default());
        let baseline = launch_replica_set(&plans, &fabric, &layouts, |_| {}).unwrap();
        let ids: Vec<_> = baseline
            .specs
            .iter()
            .flat_map(|s| s.replica.kv_pool().workspace().regions.iter().copied())
            .collect();
        assert_eq!(ids.len(), 4);
        assert!(ids.iter().all(|id| layouts.ranks(*id).is_some()));
        drop(baseline);
        // Force failure after the second workspace attaches so rollback must cover both.
        plans[1].backend.replica.fail = true;
        let err = launch_replica_set(&plans, &fabric, &layouts, |_| {})
            .err()
            .unwrap();
        assert!(err.contains("launch d0 replica"), "{err}");
        assert!(ids.iter().all(|id| layouts.ranks(*id).is_none()));
    }

    #[test]
    fn idle_gpu_utilization_precedence_and_cli_override() {
        use super::super::parse_all_in_one_subcmd;

        let mut hw = NodeHardwareConfig::default();
        let model = ModelSettings {
            mock: true,
            idle_gpu_utilization: Some(0.95),
            ..Default::default()
        };
        let mut assignment = NodeAssignment {
            replicas: vec![
                AssignedReplicaSpec {
                    role: ReplicaRole::Prefill,
                    tier: None,
                    ep_name: "p0".into(),
                    execution: keel_router::MemberAssignment::local(1, vec![]),
                    extra_config_json: String::new(),
                },
                AssignedReplicaSpec {
                    role: ReplicaRole::Decode,
                    tier: Some(TierId::new("default")),
                    ep_name: "d0".into(),
                    execution: keel_router::MemberAssignment::local(1, vec![]),
                    extra_config_json: r#"{"idle_gpu_utilization":0.0}"#.into(),
                },
            ],
            ..Default::default()
        };

        // Inherit model default (0.95) on p0; explicit 0.0 disables on d0.
        let plans = managed_plans(&hw, &model, Path::new("."), &assignment).unwrap();
        assert_eq!(plans[0].idle_gpu_utilization, Some(0.95));
        assert_eq!(plans[1].idle_gpu_utilization, None);

        // Node hardware override wins over both role and model.
        hw.idle_gpu_utilization = Some(0.8);
        let plans = managed_plans(&hw, &model, Path::new("."), &assignment).unwrap();
        assert_eq!(plans[0].idle_gpu_utilization, Some(0.8));
        assert_eq!(plans[1].idle_gpu_utilization, Some(0.8));

        // Node hardware 0.0 explicitly disables all replicas on that node.
        hw.idle_gpu_utilization = Some(0.0);
        assignment.replicas[0].extra_config_json = r#"{"idle_gpu_utilization":0.9}"#.into();
        let plans = managed_plans(&hw, &model, Path::new("."), &assignment).unwrap();
        assert_eq!(plans[0].idle_gpu_utilization, None);

        // Legacy CLI flag.
        let cli = parse_all_in_one_subcmd::<Fixture>(vec![
            "--mock".into(),
            "--idle-gpu-utilization".into(),
            "0.95".into(),
        ])
        .unwrap()
        .unwrap();
        let direct = cli_plans(&cli, Path::new("."), NodeRole::Decode).unwrap();
        assert_eq!(direct[0].idle_gpu_utilization, Some(0.95));
        for bad in ["1.5", "1.000000001", "-1e-50", "NaN", "inf"] {
            assert!(
                parse_all_in_one_subcmd::<Fixture>(vec![
                    "--idle-gpu-utilization".into(),
                    bad.into()
                ])
                .is_err()
            );
        }
        assignment.replicas[0].extra_config_json = r#"{"idle_gpu_utilization":1.000000001}"#.into();
        assert!(managed_plans(&hw, &model, Path::new("."), &assignment).is_err());
    }
}
