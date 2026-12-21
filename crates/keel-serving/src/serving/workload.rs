use super::*;
use keel_engine_protocol::client::{startup_cancel_token, with_startup_cancel};
use std::sync::OnceLock;

/// Share the agent's cancellation signal and preserve the originating error
/// when cancellation also interrupts a sibling's IPC wait.
struct Startup {
    cancel: Arc<AtomicBool>,
    failure: OnceLock<String>,
}

impl Startup {
    fn run<T>(&self, work: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
        if self.cancel.load(Ordering::Acquire) {
            return Err(self
                .failure
                .get()
                .cloned()
                .unwrap_or_else(|| "workload startup cancelled".into()));
        }
        with_startup_cancel(self.cancel.clone(), work).map_err(|error| {
            let reason = self.failure.get_or_init(|| error);
            self.cancel.store(true, Ordering::Release);
            reason.clone()
        })
    }
}

struct MockDirectory(PathBuf);
impl Drop for MockDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(super) struct LoadedModel<D: Deployment> {
    pub(super) model: Arc<D::Model>,
    pub(super) checkpoint_dir: PathBuf,
    _temporary: Option<MockDirectory>,
}

pub(super) fn load_model_params<D: Deployment>(
    model_path: Option<&Path>,
    model_id: &str,
    mock: bool,
    options: &D::ModelOptions,
) -> Result<LoadedModel<D>, String> {
    let (checkpoint_dir, temporary) = match model_path {
        Some(path) => (path.to_path_buf(), None),
        None if mock => {
            let id = NEXT_MOCK_ID.fetch_add(1, Ordering::Relaxed);
            let dir = env::temp_dir().join(format!("keel-synth-{}-{id}", std::process::id()));
            fs::create_dir(&dir).map_err(|e| format!("create synthetic checkpoint dir: {e}"))?;
            let guard = MockDirectory(dir.clone());
            D::write_mock(&dir)?;
            (dir, Some(guard))
        }
        None => return Err("model_path is required unless mock is enabled".into()),
    };
    let model = D::load(&checkpoint_dir, model_id, options).map_err(|e| {
        format!(
            "failed to load {model_id} checkpoint '{}': {e}",
            checkpoint_dir.display()
        )
    })?;
    Ok(LoadedModel {
        model: Arc::new(model),
        checkpoint_dir,
        _temporary: temporary,
    })
}

pub(super) fn load_model<D: Deployment>(
    cfg: &StandaloneConfig<D>,
) -> Result<LoadedModel<D>, String> {
    load_model_params::<D>(
        cfg.model_path.as_deref(),
        &cfg.model_id,
        cfg.mock,
        &cfg.backend.model,
    )
}
// ---------------------------------------------------------------------------
// Managed Node WorkloadFactory (NodeAgent <-> NodeAssignment)
// ---------------------------------------------------------------------------

type ModelCacheKey = (Option<PathBuf>, String, bool, Vec<u8>);

pub(super) struct NodeWorkloads<D: Deployment> {
    hooks: Arc<crate::hooks::LocalHooks>,
    speculation: Option<keel_engine::SpeculationOptions>,
    execution: Execution,
    hardware: NodeHardwareConfig<D>,
    affinity: keel_runtime::affinity::CpuAffinityConfig,
    topology: Option<keel_runtime::affinity::CpuTopology>,
    transport_peer_addr: String,
    advertised_link_addr: Option<String>,
    worker_threads: usize,
    constraint_pool: Option<keel_preprocess::PoolConfig>,
    model_cache: Mutex<HashMap<ModelCacheKey, Arc<LoadedModel<D>>>>,
}

impl<D: Deployment> NodeWorkloads<D> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        hooks: Arc<crate::hooks::LocalHooks>,
        speculation: Option<keel_engine::SpeculationOptions>,
        execution: Execution,
        hardware: NodeHardwareConfig<D>,
        affinity: keel_runtime::affinity::CpuAffinityConfig,
        topology: Option<keel_runtime::affinity::CpuTopology>,
        transport_peer_addr: String,
        advertised_link_addr: Option<String>,
        worker_threads: usize,
        constraint_pool: Option<keel_preprocess::PoolConfig>,
    ) -> Self {
        Self {
            hooks,
            speculation,
            execution,
            hardware,
            affinity,
            topology,
            transport_peer_addr,
            advertised_link_addr,
            worker_threads,
            constraint_pool,
            model_cache: Mutex::new(HashMap::new()),
        }
    }

    fn get_or_load_model(
        &self,
        model_path: Option<&Path>,
        model_id: &str,
        mock: bool,
        options: &D::ModelOptions,
    ) -> Result<Arc<LoadedModel<D>>, String> {
        let key: ModelCacheKey = (
            model_path.map(Path::to_path_buf),
            model_id.to_owned(),
            mock,
            serde_json::to_vec(options).map_err(|e| e.to_string())?,
        );
        if let Some(cached) = self.model_cache.lock().get(&key).cloned() {
            return Ok(cached);
        }
        let loaded = Arc::new(load_model_params::<D>(model_path, model_id, mock, options)?);
        let mut cache = self.model_cache.lock();
        Ok(cache.entry(key).or_insert_with(|| loaded.clone()).clone())
    }
}

impl<D: Deployment> WorkloadFactory for NodeWorkloads<D> {
    fn build_workload(
        &self,
        assignment: &NodeAssignment,
        ctx: &WorkloadContext<'_>,
    ) -> Result<BuiltNodeWorkload, String> {
        let model_cfg: AssignedModelConfig<D> = if assignment.model_config_json.trim().is_empty() {
            AssignedModelConfig::default()
        } else {
            serde_json::from_str(&assignment.model_config_json)
                .map_err(|e| format!("parse assignment model_config_json: {e}"))?
        };
        if model_cfg.mock && model_cfg.dry_run {
            return Err("assignment cannot enable both mock and dry_run".into());
        }

        // Reject an incompatible assignment before reserving any model resources.
        let preprocessing = assignment
            .preprocess
            .as_ref()
            .map(|spec| {
                WorkerPlan::assigned(
                    spec,
                    &model_cfg,
                    self.worker_threads,
                    self.constraint_pool.as_ref(),
                )
            })
            .transpose()?;
        if !model_cfg.mock && !model_cfg.dry_run && D::uses_cuda(&model_cfg.backend) {
            for spec in &assignment.replicas {
                spec.execution.validate()?;
            }
            keel_node::devices::validate_gpu_groups(
                &self.hardware.cuda_devices,
                assignment.replicas.iter().map(|rep| {
                    let m = rep.execution.local_plan().expect("validated member");
                    (m.devices.len() as u32, m.devices.as_slice())
                }),
            )?;
        }

        for spec in &assignment.replicas {
            spec.execution.validate()?;
            let local = spec.execution.local_plan()?;
            if spec.execution.group.distributed()
                && (local.node != ctx.node_id || local.incarnation != ctx.incarnation)
            {
                return Err("member assignment targets a different node instance".into());
            }
        }
        let loaded = self.get_or_load_model(
            model_cfg.model_path.as_deref(),
            &model_cfg.model_id,
            model_cfg.mock,
            &model_cfg.backend,
        )?;

        let prof = D::profile_startup();
        let t_bw0 = Instant::now();
        let mut plans = managed_plans(
            &self.hardware,
            &model_cfg,
            &loaded.checkpoint_dir,
            assignment,
        )?;
        if !plans.is_empty() {
            let rep_inputs: Vec<(&str, u32, &[String])> = plans
                .iter()
                .map(|p| {
                    (
                        p.ep_name.as_str(),
                        p.execution
                            .local_plan()
                            .expect("validated member")
                            .ranks
                            .len() as u32,
                        p.devices.as_slice(),
                    )
                })
                .collect();
            if let Some(affinity_plan) = execution::plan_assigned_replicas::<D>(
                &self.affinity,
                self.topology.as_ref(),
                &rep_inputs,
            ) {
                for (plan, rep_aff) in plans.iter_mut().zip(affinity_plan.replicas.iter()) {
                    if !rep_aff.cpus.is_empty() {
                        plan.cpu_affinity = Some(rep_aff.cpus.to_vec());
                    }
                    plan.rank_cpusets = rep_aff
                        .rank_cpus
                        .iter()
                        .map(keel_runtime::affinity::CpuSet::to_cpulist_string)
                        .collect();
                }
            }
        }
        // Start all headless workers before any coordinator can wait for a peer.
        // This ordering also permits two colocated groups with opposite leaders.
        let mut members = Vec::new();
        for p in plans.iter().filter(|p| !p.execution.is_coordinator()) {
            D::validate_plan(p)?;
            let mut cmd = if p.mock {
                let mut cmd = std::process::Command::new(keel_engine_mock::mock_binary_path());
                cmd.arg("--member-json").arg(
                    serde_json::to_string(&launch::mock_distribution(p)?)
                        .map_err(|e| e.to_string())?,
                );
                cmd
            } else {
                D::member_command(p)?
            };
            if !p.devices.is_empty() {
                cmd.env("CUDA_VISIBLE_DEVICES", p.devices.join(","));
            }
            if !p.rank_cpusets.is_empty() {
                cmd.env("KEEL_RANK_CPUSETS", p.rank_cpusets.join(";"));
            }
            members.push(
                keel_engine_protocol::client::MemberProcess::spawn(cmd, p.cpu_affinity.as_deref())
                    .map_err(|e| {
                        format!("start member {} for {}: {e}", p.execution.member, p.ep_name)
                    })?,
            );
        }
        plans.retain(|p| p.execution.is_coordinator());
        let storage: Vec<_> = assignment
            .storages
            .iter()
            .map(|st| {
                (
                    StoragePoolSpec {
                        file_lifetime: self
                            .hardware
                            .storage
                            .iter()
                            .find(|volume| volume.path == Path::new(&st.path))
                            .map(|volume| volume.file_lifetime)
                            .unwrap_or_default(),
                        dir: st.path.clone().into(),
                        priority: st.priority,
                        size_bytes: st.max_bytes,
                    },
                    st.scope,
                )
            })
            .collect();
        // A snapshot keeps the directory owners alive through either rollback or
        // publication. A deployment without early negotiation uses the same path
        // after launch.
        let snapshot = OnceLock::new();
        let startup = &Startup {
            cancel: startup_cancel_token().unwrap_or_default(),
            failure: OnceLock::new(),
        };
        let allocate = |caches| -> Result<_, String> {
            tiers::build_tiers(
                Some(caches),
                ctx.fabric,
                ctx.layouts,
                HostTierPlan {
                    local: PersistentCapacity::from_limits(
                        assignment.host_local_slots,
                        Some(assignment.host_local_bytes),
                    )?,
                    pooled: PersistentCapacity::from_limits(
                        assignment.host_pool_slots,
                        Some(assignment.host_pool_bytes),
                    )?,
                    handoff_staging_slots: assignment.handoff_staging_slots,
                    prefer_locked: true,
                },
                keel_node::FrontierBudgetConfig::new(
                    assignment.host_local_frontier_bytes,
                    assignment.host_pool_frontier_bytes,
                ),
                &storage,
                self.hooks.enabled().then_some(&self.hooks),
            )
        };
        let start_worker = |plan: WorkerPlan<'_>| -> Result<_, String> {
            let started = Instant::now();
            // No event loop drives this source until the final domain is installed.
            let live = keel_gateway::admission::LiveAdmission::new(
                &plan.extra.admission,
                usize::MAX,
                plan.stash_bytes,
            )?;
            let worker = plan.build_controlled::<D>(
                &loaded.model,
                keel_engine::Domain {
                    cache_compat: 0,
                    page_tokens: 0,
                    kinds: Vec::new(),
                },
                WorkerHost {
                    link: ctx.link,
                    router: ctx.router_addr,
                    advertised: self.advertised_link_addr.as_deref(),
                    transport: Some((ctx.fabric, &self.transport_peer_addr)),
                    pool: ctx.pool,
                },
                Some(&live),
            )?;
            Ok((worker, live, started.elapsed()))
        };
        let (group, request_replicas, early, prepared, replicas_dur) =
            thread::scope(|scope| -> Result<_, String> {
                let prep = preprocessing
                    .map(|plan| {
                        thread::Builder::new()
                            .name("keel-preprocess-start".into())
                            .spawn_scoped(scope, move || startup.run(|| start_worker(plan)))
                    })
                    .transpose()
                    .map_err(|e| format!("spawn preprocessing startup: {e}"))?;
                let mut allocation = None;
                let negotiated = |caches: &keel_node::CachePartitions| {
                    let bindings = snapshot.get_or_init(|| caches.clone());
                    allocation = Some(startup.run(|| {
                        thread::Builder::new()
                            .name("keel-tier-start".into())
                            .spawn_scoped(scope, move || startup.run(|| allocate(bindings)))
                            .map_err(|e| format!("spawn tier startup: {e}"))
                    }));
                };
                let fleet = {
                    let _scope = self.execution.engine_scope()?;
                    startup.run(|| {
                        launch::launch_fleet_with_partitions(
                            self.speculation,
                            plans,
                            ctx.fabric,
                            ctx.layouts,
                            negotiated,
                        )
                    })
                };
                let replicas_dur = t_bw0.elapsed();
                let prepared = prep
                    .map(|job| {
                        job.join()
                            .map_err(|_| "preprocessing startup panicked".to_string())
                            .and_then(|r| r)
                    })
                    .transpose();
                let early = allocation
                    .map(|job| {
                        job?.join()
                            .map_err(|_| "tier startup panicked".to_string())?
                    })
                    .transpose();
                let (group, requests) = fleet?;
                Ok((group, requests, early?, prepared?, replicas_dur))
            })?;
        let tiers = match (early, group.as_ref()) {
            (Some(tiers), Some(group))
                if snapshot
                    .get()
                    .is_some_and(|c| c.same_bindings(&group.caches)) =>
            {
                tiers
            }
            (Some(_), _) => return Err("cache partitions changed during workspace binding".into()),
            (None, Some(group)) => startup.run(|| allocate(&group.caches))?,
            (None, None) => tiers::PendingTiers::default(),
        };
        let pools_dur = tiers.host_dur + tiers.frontier_dur + tiers.storage_dur;
        let mut preprocess_dur = Duration::ZERO;
        let mut preprocess_info = None;
        let mut options = WorkloadOptions {
            members,
            max_outbound_pending_frames: assignment.max_outbound_pending_frames,
            max_outbound_pending_bytes: assignment.max_outbound_pending_bytes,
            ..WorkloadOptions::default()
        };
        let mut guard: Option<Box<dyn std::any::Any + Send>> = None;
        if let Some((mut worker, live, elapsed)) = prepared {
            let finalize = Instant::now();
            let domain = group
                .as_ref()
                .and_then(|g| g.caches.preprocess_domain())
                .unwrap_or_else(|| {
                    D::initial_domain(
                        &loaded.model,
                        if group.is_none() && request_replicas.is_empty() {
                            model_cfg.page_tokens
                        } else {
                            0
                        },
                    )
                });
            worker.handler.set_domain(domain);
            options.preprocess_tuning =
                Some(Box::new(live::worker_control::<D>(&mut worker, live)));
            options.chunk_migration = worker.source.worker().chunk_migration_control();
            options.preprocess_drain = Some(worker.source.worker().drain_control());
            options.preprocess_load = Some(worker.load);
            guard = Some(Box::new(
                keel_preprocess::worker::PreprocessRuntimeGuard::start(
                    self.execution.loop_config(2, false),
                    worker.source,
                )?,
            ));
            preprocess_info = Some(worker.info);
            preprocess_dur = elapsed + finalize.elapsed();
        }

        let output_factory: Arc<dyn StreamOutputFactory> = D::output_factory(loaded.model.clone());

        if startup.cancel.load(Ordering::Acquire) {
            return Err("workload startup cancelled".into());
        }
        let total = t_bw0.elapsed();
        eprintln!(
            "keel-node: build_workload phases (node={} gen={}): replicas={:.2}s host_pools={:.2}s frontier_pools={:.2}s storage_pools={:.2}s preprocessing={:.2}s total={:.2}s",
            ctx.node_id.0,
            assignment.generation,
            replicas_dur.as_secs_f64(),
            tiers.host_dur.as_secs_f64(),
            tiers.frontier_dur.as_secs_f64(),
            tiers.storage_dur.as_secs_f64(),
            preprocess_dur.as_secs_f64(),
            total.as_secs_f64(),
        );
        keel_observability::Event::new("node", "workload.build_phases")
            .num("node", ctx.node_id.0.into())
            .num("incarnation", ctx.incarnation.0)
            .num("assignment_generation", assignment.generation)
            .duration("replicas_us", replicas_dur)
            .duration("host_pools_us", tiers.host_dur)
            .duration("frontier_pools_us", tiers.frontier_dur)
            .duration("storage_pools_us", tiers.storage_dur)
            .duration("pools_total_us", pools_dur)
            .duration("preprocessing_us", preprocess_dur)
            .duration("total_us", total)
            .emit();
        if prof {
            eprintln!(
                "[startup-profile rust] build_workload: total={:.2}s replicas={:.2}s host_storage_pools={:.2}s",
                total.as_secs_f64(),
                replicas_dur.as_secs_f64(),
                pools_dur.as_secs_f64(),
            );
        }

        let tiers::Tiers {
            host: host_pools,
            frontier: frontier_pools,
            storage,
        } = tiers.commit();
        let storage_pools = storage.into_iter().map(|(att, _, _)| att).collect();
        Ok(BuiltNodeWorkload {
            request_replicas,
            options,
            replicas: group.map(|g| g.specs).unwrap_or_default(),
            host_pools,
            frontier_pools,
            storage_pools,
            preprocess_info,
            output_factory,
            guard,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tier_failure_interrupts_engine_wait_without_masking_the_error() {
        let startup = Startup {
            cancel: Arc::default(),
            failure: OnceLock::new(),
        };
        let result: Result<(), String> = startup.run(|| {
            let token = startup_cancel_token().unwrap();
            thread::scope(|scope| {
                let abort =
                    scope.spawn(|| startup.run::<()>(|| Err("tier allocation failed".into())));
                assert!(abort.join().unwrap().is_err());
            });
            assert!(token.load(Ordering::Acquire));
            Err("engine wait cancelled".into())
        });
        assert_eq!(result.unwrap_err(), "tier allocation failed");
        assert!(startup_cancel_token().is_none());
    }
}
