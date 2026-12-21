//! Standalone `keel-engram-host` binary: serves node-wide auxiliary tables over UDS.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use keel_models::deepseek_v41::engram::{
    EngramHasher, EngramHostServer, EngramLayoutConfig, EngramTableStore,
};
use keel_runtime::affinity::{
    CpuAffinityConfig, CpuPlan, CpuPlanRequest, CpuSet, CpuTopology,
    apply_current_process_affinity, apply_numa_interleave_self, discover_all_local_gpu_numa_nodes,
    resolve_cpuset_spec,
};

static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_shutdown_signal(_sig: libc::c_int) {
    SHUTDOWN_REQUESTED.store(true, Ordering::Release);
}

fn install_signal_handlers() {
    // SAFETY: `handle_shutdown_signal` only performs an async-signal-safe atomic store.
    unsafe {
        libc::signal(
            libc::SIGINT,
            (handle_shutdown_signal as extern "C" fn(libc::c_int)) as libc::sighandler_t,
        );
        libc::signal(
            libc::SIGTERM,
            (handle_shutdown_signal as extern "C" fn(libc::c_int)) as libc::sighandler_t,
        );
    }
}

fn parse_bool_flag(raw: &str, flag: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        other => Err(format!("invalid boolean value {other:?} for {flag}")),
    }
}

fn build_auto_engram_cpuset(topo: &CpuTopology, cfg: &CpuAffinityConfig) -> (CpuSet, CpuPlan) {
    let gpu_numas = discover_all_local_gpu_numa_nodes();
    let replicas =
        <keel_models::deepseek_v41::Deployment as keel_serving::Deployment>::provisional_replicas(
            &gpu_numas,
        );
    let req = CpuPlanRequest {
        replicas,
        include_node: true,
        include_master: cfg.colocated_master,
        include_auxiliary: true,
        include_preprocess: true,
    };
    let plan = CpuPlan::plan(topo, cfg, &req);
    (plan.auxiliary.clone(), plan)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    install_signal_handlers();

    let mut args = std::env::args().skip(1);
    let mut uds_path: Option<PathBuf> = None;
    let mut config_path: Option<PathBuf> = None;
    let mut model_dir: Option<PathBuf> = None;
    let mut synthetic = false;
    let mut resident = false;
    let mut checkpoint: Option<PathBuf> = None;
    let mut threads_explicit: Option<usize> = None;
    let mut cpuset_arg = "auto".to_owned();
    let mut engram_cpus: usize = 16;
    let mut os_reserve_cpus: usize = 16;
    let mut node_cpus: usize = 16;
    let mut replica_cpus_per_rank: usize = CpuAffinityConfig::default().replica_cpus_per_rank;
    let mut master_cpus: usize = CpuAffinityConfig::default().master_cpus;
    let mut preprocess_cpus_opt: Option<usize> = None;
    let mut colocated_master = false;
    let mut numa_interleave_opt: Option<bool> = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--uds" => uds_path = Some(PathBuf::from(args.next().ok_or("--uds requires a path")?)),
            "--config" => {
                config_path = Some(PathBuf::from(
                    args.next().ok_or("--config requires a path")?,
                ))
            }
            "--synthetic" => synthetic = true,
            "--resident" => resident = true,
            "--checkpoint" => {
                checkpoint = Some(PathBuf::from(
                    args.next().ok_or("--checkpoint requires a path")?,
                ))
            }
            "--model-dir" => {
                model_dir = Some(PathBuf::from(
                    args.next().ok_or("--model-dir requires a path")?,
                ))
            }
            "--threads" => {
                threads_explicit = Some(
                    args.next()
                        .ok_or("--threads requires an integer")?
                        .parse()?,
                );
            }
            "--cpuset" => {
                cpuset_arg = args
                    .next()
                    .ok_or("--cpuset requires auto, off, or a cpulist")?;
            }
            "--engram-cpus" => {
                engram_cpus = args
                    .next()
                    .ok_or("--engram-cpus requires an integer")?
                    .parse()?;
            }
            "--os-reserve-cpus" => {
                os_reserve_cpus = args
                    .next()
                    .ok_or("--os-reserve-cpus requires an integer")?
                    .parse()?;
            }
            "--node-cpus" => {
                node_cpus = args
                    .next()
                    .ok_or("--node-cpus requires an integer")?
                    .parse()?;
            }
            "--replica-cpus-per-rank" => {
                replica_cpus_per_rank = args
                    .next()
                    .ok_or("--replica-cpus-per-rank requires an integer")?
                    .parse()?;
            }
            "--master-cpus" => {
                master_cpus = args
                    .next()
                    .ok_or("--master-cpus requires an integer")?
                    .parse()?;
            }
            "--preprocess-cpus" => {
                preprocess_cpus_opt = Some(
                    args.next()
                        .ok_or("--preprocess-cpus requires an integer")?
                        .parse()?,
                );
            }
            "--colocated-master" => colocated_master = true,
            "--numa-interleave" => numa_interleave_opt = Some(true),
            "--no-numa-interleave" => numa_interleave_opt = Some(false),
            other => {
                if let Some(val) = other.strip_prefix("--numa-interleave=") {
                    numa_interleave_opt = Some(parse_bool_flag(val, "--numa-interleave")?);
                } else {
                    return Err(format!("unknown argument: {other}").into());
                }
            }
        }
    }

    let uds = uds_path.ok_or("--uds <path> is required")?;
    let cfg_file = config_path.ok_or("--config <engram_meta.json> is required")?;

    // Discover topology and apply CPU affinity + NUMA interleave BEFORE allocating resident
    // tables or spawning worker threads so every page and worker inherits the binding.
    let topo = CpuTopology::from_sysfs().ok();
    let applied_cpuset: Option<CpuSet> = match cpuset_arg.trim().to_ascii_lowercase().as_str() {
        "off" | "none" => None,
        "auto" => {
            if let Some(ref t) = topo
                && t.total_cpus() > 0
            {
                let preprocess_cpus =
                    preprocess_cpus_opt.unwrap_or(if colocated_master { 16 } else { 64 });
                let cfg = CpuAffinityConfig {
                    replica_cpus_per_rank,
                    os_reserve_cpus,
                    node_cpus,
                    master_cpus,
                    auxiliary_cpus: engram_cpus,
                    preprocess_cpus,
                    colocated_master,
                    ..CpuAffinityConfig::default()
                };
                let (set, plan) = build_auto_engram_cpuset(t, &cfg);
                eprintln!("keel-engram-host: topology: {}", t.summary());
                eprintln!("keel-engram-host: affinity plan: {}", plan.summary());
                if !set.is_empty() {
                    if let Err(err) = apply_current_process_affinity(&set) {
                        eprintln!("keel-engram-host: warning: failed to apply cpuset {set}: {err}");
                        None
                    } else {
                        Some(set)
                    }
                } else {
                    None
                }
            } else {
                None
            }
        }
        _ => {
            let set = if let Some(ref t) = topo {
                resolve_cpuset_spec(&cpuset_arg, t)?
            } else {
                CpuSet::parse_cpulist(&cpuset_arg)?
            };
            if set.is_empty() {
                return Err(format!(
                    "--cpuset {cpuset_arg:?} has no overlap with this pod's allowed CPUs"
                )
                .into());
            }
            apply_current_process_affinity(&set)?;
            Some(set)
        }
    };

    // Default `--numa-interleave` to true when `--resident` is requested so 200+ GiB tables
    // spread evenly across NUMA 0 and NUMA 1 instead of saturating one socket's DRAM.
    let numa_interleave = numa_interleave_opt.unwrap_or(resident);
    let interleaved_nodes: Vec<u16> = if numa_interleave {
        let target_nodes = topo.as_ref().map(|t| t.numa_nodes()).unwrap_or(&[]);
        match apply_numa_interleave_self(target_nodes) {
            Ok(nodes) => nodes,
            Err(err) => {
                eprintln!(
                    "keel-engram-host: warning: failed to enable NUMA interleave ({err}); continuing with default memory policy"
                );
                Vec::new()
            }
        }
    } else {
        Vec::new()
    };

    let threads: usize = threads_explicit.unwrap_or_else(|| {
        if let Some(ref set) = applied_cpuset {
            set.len().max(1)
        } else {
            std::thread::available_parallelism()
                .map(|n| n.get().min(16))
                .unwrap_or(4)
        }
    });

    let cfg: EngramLayoutConfig = serde_json::from_slice(&std::fs::read(&cfg_file)?)?;
    let hasher = EngramHasher::from_config(cfg).map_err(std::io::Error::other)?;
    let load = if resident {
        EngramTableStore::resident_for_checkpoint
    } else {
        EngramTableStore::from_tables_for_checkpoint
    };
    let cfg_canonical = std::fs::canonicalize(&cfg_file)
        .unwrap_or_else(|_| cfg_file.clone())
        .to_string_lossy()
        .into_owned();
    let t_load = std::time::Instant::now();
    let store = match (model_dir, synthetic) {
        (Some(dir), false) => Arc::new(
            load(hasher, &dir, checkpoint.as_deref().unwrap_or(&dir), threads)?
                .with_meta_path(cfg_canonical),
        ),
        (None, true) if checkpoint.is_none() => {
            Arc::new(EngramTableStore::synthetic(hasher, threads).with_meta_path(cfg_canonical))
        }
        _ => return Err("specify --model-dir for a checkpoint or --synthetic for testing".into()),
    };
    let load_secs = t_load.elapsed().as_secs_f64();
    let layout = if store.is_record272() {
        "record272"
    } else {
        "split"
    };

    let server = EngramHostServer::start(&uds, store.clone())?;
    eprintln!(
        "keel-engram-host: ready uds={} synthetic={synthetic} resident={resident} layout={layout} layers={:?} tables={} total_table_bytes={} threads={threads} load_secs={load_secs:.2} cpuset={} numa_interleave={:?}",
        uds.display(),
        store.hasher.layer_ids,
        store.layers.len(),
        store.total_table_bytes(),
        applied_cpuset
            .as_ref()
            .map(CpuSet::to_cpulist_string)
            .unwrap_or_else(|| "off".into()),
        interleaved_nodes,
    );

    while !SHUTDOWN_REQUESTED.load(Ordering::Acquire) {
        std::thread::sleep(Duration::from_millis(50));
    }
    eprintln!("keel-engram-host: shutting down uds={}", uds.display());
    server.stop();
    Ok(())
}
