//! Translate deployment settings and `[affinity]` topology plans into local resource bindings.
use keel_node::execution::{Execution, ExecutionOptions};
use keel_runtime::affinity::{
    AffinityMode, CpuAffinityConfig, CpuPlan, CpuPlanRequest, CpuSet, CpuTopology,
    ReplicaAffinityRequest, apply_current_thread_affinity, discover_all_local_gpu_numa_nodes,
    discover_gpu_numa_nodes,
};
use std::{env, time::Duration};

fn setting(name: &str) -> Result<Option<String>, String> {
    match env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(env::VarError::NotPresent) => Ok(None),
        Err(e) => Err(format!("{name}: {e}")),
    }
}

fn count(name: &str) -> Result<Option<usize>, String> {
    setting(name)?
        .map(|s| {
            s.parse()
                .map_err(|_| format!("{name} requires an unsigned integer"))
        })
        .transpose()
}

fn enabled(name: &str) -> Result<bool, String> {
    match count(name)? {
        None | Some(0) => Ok(false),
        Some(1) => Ok(true),
        _ => Err(format!("{name} must be 0 or 1")),
    }
}

fn dedicated_router(value: Option<&str>) -> Result<bool, String> {
    match value {
        None | Some("1" | "true") => Ok(true),
        Some("0" | "false") => Ok(false),
        _ => Err("KEEL_DEDICATED_ROUTER must be 0, 1, false or true".into()),
    }
}

fn loop_names<'a>(names: &[&'a str], embedded_router: bool) -> Result<Vec<&'a str>, String> {
    let mut names = names.to_vec();
    if embedded_router && dedicated_router(setting("KEEL_DEDICATED_ROUTER")?.as_deref())? {
        names.push("router-loop");
    }
    Ok(names)
}

fn micros(name: &str) -> Result<Option<Duration>, String> {
    Ok(count(name)?.map(|n| Duration::from_micros(n as u64)))
}

fn base_options() -> Result<ExecutionOptions, String> {
    Ok(ExecutionOptions {
        pin: None,
        extra_threads: count("KEEL_EXTRA_WORKERS")?.unwrap_or(0),
        round: micros("KEEL_ROUND_US")?,
        stats: enabled("KEEL_LATENCY_STATS")?,
        spin: micros("KEEL_SPIN_US")?,
        router_spin: micros("KEEL_ROUTER_SPIN_US")?,
    })
}

pub(super) fn configure(
    names: &[&str],
    workers: usize,
    embedded_router: bool,
    fabric: bool,
    engine: bool,
) -> Result<Execution, String> {
    let names = loop_names(names, embedded_router)?;
    let pin = if enabled("KEEL_PIN_CPUS")? {
        let engine_cpus = count("KEEL_ENGINE_HOST_CPUS")?.unwrap_or(0);
        let transport = if fabric {
            count("KEEL_TRANSPORT_CPUS")?.unwrap_or(1)
        } else {
            0
        };

        Some((transport, if engine { engine_cpus } else { 0 }))
    } else {
        None
    };
    let mut opts = base_options()?;
    opts.pin = pin;
    Execution::new(names, workers, opts)
}

/// Configures execution and native topology-aware CPU affinity for the managed master.
pub(super) fn configure_master<D: super::Deployment>(
    affinity: &CpuAffinityConfig,
    names: &[&str],
    workers: usize,
    with_preprocess: bool,
) -> Result<Execution, String> {
    let command = D::COMMAND;
    if affinity.mode == AffinityMode::Off || enabled("KEEL_PIN_CPUS")? {
        return configure(names, workers, true, with_preprocess, false);
    }

    let topo = match CpuTopology::from_sysfs() {
        Ok(t) if t.total_cpus() > 0 => t,
        Ok(_) => return configure(names, workers, true, with_preprocess, false),
        Err(err) => {
            eprintln!(
                "{command} [master]: warning: affinity topology discovery failed ({err}), running unpinned"
            );
            return configure(names, workers, true, with_preprocess, false);
        }
    };

    let replicas = if affinity.colocated_node {
        let mut gpus = discover_all_local_gpu_numa_nodes();
        if gpus.is_empty() && affinity.colocated_gpus > 0 {
            gpus = vec![None; affinity.colocated_gpus];
        }
        D::provisional_replicas(&gpus)
    } else {
        Vec::new()
    };

    let req = CpuPlanRequest {
        replicas,
        include_node: affinity.colocated_node,
        include_master: true,
        include_auxiliary: affinity.colocated_node
            && D::HAS_AUXILIARY_HOST
            && affinity.auxiliary_cpus > 0,
        include_preprocess: with_preprocess && affinity.preprocess_cpus > 0,
    };
    let plan = CpuPlan::plan(&topo, affinity, &req);
    eprintln!("{command} [master]: topology: {}", topo.summary());
    eprintln!("{command} [master]: affinity plan: {}", plan.summary());

    if !plan.master.is_empty()
        && let Err(err) = apply_current_thread_affinity(&plan.master)
    {
        eprintln!(
            "{command} [master]: warning: failed to bind master main thread to {}: {err}",
            plan.master
        );
    }

    let loop_names = loop_names(names, true)?;
    let service_set = if !plan.master.is_empty() {
        plan.master.clone()
    } else {
        topo.allowed().clone()
    };
    let compute_set = if !plan.preprocess.is_empty() {
        plan.preprocess.clone()
    } else {
        service_set.clone()
    };
    let loop_sets = vec![service_set.clone(); loop_names.len()];
    let transport_set = with_preprocess.then_some(&service_set);

    Execution::with_affinity_sets(
        loop_names,
        workers,
        base_options()?,
        loop_sets,
        transport_set,
        &compute_set,
        &service_set,
    )
}

/// Configures execution and native topology-aware CPU affinity for the managed node.
pub(super) fn configure_node<D: super::Deployment>(
    affinity: &CpuAffinityConfig,
    cuda_devices: &[String],
    names: &[&str],
    workers: usize,
) -> Result<(Execution, Option<CpuTopology>), String> {
    let command = D::COMMAND;
    if affinity.mode == AffinityMode::Off || enabled("KEEL_PIN_CPUS")? {
        return Ok((configure(names, workers, false, true, true)?, None));
    }

    let topo = match CpuTopology::from_sysfs() {
        Ok(t) if t.total_cpus() > 0 => t,
        Ok(_) => return Ok((configure(names, workers, false, true, true)?, None)),
        Err(err) => {
            eprintln!(
                "{command} [node]: warning: affinity topology discovery failed ({err}), running unpinned"
            );
            return Ok((configure(names, workers, false, true, true)?, None));
        }
    };

    let gpu_numas = discover_gpu_numa_nodes(cuda_devices);
    let replicas = D::provisional_replicas(&gpu_numas);
    let req = CpuPlanRequest {
        replicas,
        include_node: true,
        include_master: affinity.colocated_master && affinity.master_cpus > 0,
        include_auxiliary: D::HAS_AUXILIARY_HOST && affinity.auxiliary_cpus > 0,
        include_preprocess: affinity.preprocess_cpus > 0,
    };
    let plan = CpuPlan::plan(&topo, affinity, &req);
    eprintln!("{command} [node]: topology: {}", topo.summary());
    eprintln!("{command} [node]: affinity plan: {}", plan.summary());

    if !plan.node.is_empty()
        && let Err(err) = apply_current_thread_affinity(&plan.node)
    {
        eprintln!(
            "{command} [node]: warning: failed to bind node main thread to {}: {err}",
            plan.node
        );
    }

    let node_set = if !plan.node.is_empty() {
        plan.node.clone()
    } else {
        topo.allowed().clone()
    };
    let preprocess_set = if !plan.preprocess.is_empty() {
        plan.preprocess.clone()
    } else {
        node_set.clone()
    };

    // Pin link & agent loops to `plan.node`, and the preprocess loop to `plan.preprocess`.
    let loop_sets: Vec<CpuSet> = names
        .iter()
        .map(|&name| {
            if name.contains("preprocess") {
                preprocess_set.clone()
            } else {
                node_set.clone()
            }
        })
        .collect();

    let exec = Execution::with_affinity_sets(
        names.to_vec(),
        workers,
        base_options()?,
        loop_sets,
        Some(&node_set),
        &preprocess_set,
        &node_set,
    )?;
    Ok((exec, Some(topo)))
}

/// Computes exact per-replica and per-rank CPU affinity sets for assigned replicas on a node.
pub(super) fn plan_assigned_replicas<D: super::Deployment>(
    affinity: &CpuAffinityConfig,
    topology: Option<&CpuTopology>,
    replicas: &[(&str, u32, &[String])],
) -> Option<CpuPlan> {
    let command = D::COMMAND;
    if affinity.mode == AffinityMode::Off || replicas.is_empty() {
        return None;
    }
    let owned_topo;
    let topo = match topology {
        Some(t) => t,
        None => {
            owned_topo = CpuTopology::from_sysfs().ok()?;
            &owned_topo
        }
    };
    if topo.total_cpus() == 0 {
        return None;
    }

    let rep_reqs: Vec<ReplicaAffinityRequest> = replicas
        .iter()
        .map(|&(name, tp, devices)| ReplicaAffinityRequest {
            name: name.to_owned(),
            tp: tp.max(1) as usize,
            gpu_numa_nodes: discover_gpu_numa_nodes(devices),
        })
        .collect();
    let req = CpuPlanRequest {
        replicas: rep_reqs,
        include_node: true,
        include_master: affinity.colocated_master && affinity.master_cpus > 0,
        include_auxiliary: D::HAS_AUXILIARY_HOST && affinity.auxiliary_cpus > 0,
        include_preprocess: affinity.preprocess_cpus > 0,
    };
    let plan = CpuPlan::plan(topo, affinity, &req);
    eprintln!(
        "{command} [node]: assigned replica affinity: {}",
        plan.summary()
    );
    Some(plan)
}

/// Configures execution and native CPU affinity for standalone `gateway.toml` mode.
pub(super) fn configure_gateway(
    command: &str,
    affinity: &CpuAffinityConfig,
    names: &[&str],
    workers: usize,
    with_preprocess: bool,
) -> Result<Execution, String> {
    if affinity.mode == AffinityMode::Off || enabled("KEEL_PIN_CPUS")? {
        return configure(names, workers, false, with_preprocess, false);
    }

    let topo = match CpuTopology::from_sysfs() {
        Ok(t) if t.total_cpus() > 0 => t,
        Ok(_) => return configure(names, workers, false, with_preprocess, false),
        Err(err) => {
            eprintln!(
                "{command} [gateway]: warning: affinity topology discovery failed ({err}), running unpinned"
            );
            return configure(names, workers, false, with_preprocess, false);
        }
    };

    let req = CpuPlanRequest {
        replicas: Vec::new(),
        include_node: false,
        include_master: true,
        include_auxiliary: false,
        include_preprocess: with_preprocess && affinity.preprocess_cpus > 0,
    };
    let plan = CpuPlan::plan(&topo, affinity, &req);
    eprintln!("{command} [gateway]: topology: {}", topo.summary());
    eprintln!("{command} [gateway]: affinity plan: {}", plan.summary());

    if !plan.master.is_empty()
        && let Err(err) = apply_current_thread_affinity(&plan.master)
    {
        eprintln!(
            "{command} [gateway]: warning: failed to bind gateway main thread to {}: {err}",
            plan.master
        );
    }

    let service_set = if !plan.master.is_empty() {
        plan.master.clone()
    } else {
        topo.allowed().clone()
    };
    let compute_set = if !plan.preprocess.is_empty() {
        plan.preprocess.clone()
    } else {
        service_set.clone()
    };
    let loop_sets = vec![service_set.clone(); names.len()];
    let transport_set = with_preprocess.then_some(&service_set);

    Execution::with_affinity_sets(
        names.to_vec(),
        workers,
        base_options()?,
        loop_sets,
        transport_set,
        &compute_set,
        &service_set,
    )
}

#[test]
fn router_defaults_to_dedicated_and_accepts_explicit_overrides() {
    for value in [None, Some("1"), Some("true")] {
        assert!(dedicated_router(value).unwrap());
    }
    for value in ["0", "false"] {
        assert!(!dedicated_router(Some(value)).unwrap());
    }
    assert!(dedicated_router(Some("2")).is_err());
}
