//! Resource bindings for a process with one or more local service loops.
use keel_multithread::LaneConfig;
use keel_multithread::{Pool, PoolConfig};
use keel_runtime::affinity::CpuSet;
use keel_runtime::cpu::{
    self, ComputeSpec, CpuPlan, EngineHostSpec, LoopSpec, PlanSpec, Topology, TransportSpec,
};
use keel_runtime::{LoopConfig, Runtime};
use std::time::Duration;

#[derive(Clone)]
pub struct Execution {
    names: Vec<String>,
    cpus: Option<CpuPlan>,
    workers: usize,
    extra_threads: usize,
    round: Option<Duration>,
    stats: bool,
    spin: Option<Duration>,
    router_spin: Option<Duration>,
}

/// Keep output runnable during prompt bursts. Preprocess-only processes can
/// use every worker, and single-thread configurations share by service time.
pub fn serving_lanes(threads: usize, runs_decode: bool) -> Vec<LaneConfig> {
    let mut stream = LaneConfig::new("stream");
    stream.reserved = usize::from(runs_decode && threads > 1);
    stream.weight = 4;
    let mut media = LaneConfig::new("media");
    media.max_threads = Some((threads / 2).max(1));
    vec![LaneConfig::new("preprocess"), media, stream]
}

#[derive(Debug, Default, Clone, Copy)]
pub struct ExecutionOptions {
    pub extra_threads: usize,
    pub round: Option<Duration>,
    pub stats: bool,
    pub spin: Option<Duration>,
    pub router_spin: Option<Duration>,
    /// Optional (transport CPU count, engine host CPU count) for process pinning.
    pub pin: Option<(usize, usize)>,
}

impl Execution {
    pub fn new(
        names: Vec<&str>,
        workers: usize,
        options: ExecutionOptions,
    ) -> Result<Self, String> {
        let cpus = if let Some((transport, engine_cpus)) = options.pin {
            let spec = PlanSpec {
                loops: names.iter().map(|&name| LoopSpec::new(name)).collect(),
                compute: ComputeSpec {
                    workers,
                    numa: None,
                },
                transport: TransportSpec {
                    cpus: transport,
                    ..Default::default()
                },
                engine_host: if engine_cpus > 0 {
                    vec![EngineHostSpec::new("engine", engine_cpus)]
                } else {
                    Vec::new()
                },
                ..Default::default()
            };
            let topology = Topology::detect().map_err(|e| format!("CPU topology: {e}"))?;
            let plan = CpuPlan::new(&topology, &spec).map_err(|e| format!("CPU plan: {e}"))?;
            eprintln!("keel-node: {names:?} {plan:?}");
            Some(plan)
        } else {
            None
        };

        Ok(Self {
            names: names.into_iter().map(str::to_owned).collect(),
            cpus,
            workers,
            extra_threads: options.extra_threads,
            round: options.round,
            stats: options.stats,
            spin: options.spin,
            router_spin: options.router_spin,
        })
    }

    /// Builds an [`Execution`] whose runtime loops, transport threads, blocking pool,
    /// and compute/preprocess worker pool are pinned to explicit topology-planned [`CpuSet`]s.
    pub fn with_affinity_sets(
        names: Vec<&str>,
        workers: usize,
        options: ExecutionOptions,
        loop_sets: Vec<CpuSet>,
        transport_cpus: Option<&CpuSet>,
        compute_cpus: &CpuSet,
        blocking_cpus: &CpuSet,
    ) -> Result<Self, String> {
        if loop_sets.len() != names.len() {
            return Err(format!(
                "loop CPU set count ({}) does not match loop count ({})",
                loop_sets.len(),
                names.len()
            ));
        }
        let loops: Vec<Vec<usize>> = loop_sets.into_iter().map(|s| s.to_vec()).collect();
        let compute: Vec<Vec<usize>> = if workers > 0 && !compute_cpus.is_empty() {
            vec![compute_cpus.to_vec(); workers]
        } else {
            Vec::new()
        };
        let transport = transport_cpus
            .filter(|s| !s.is_empty())
            .map(CpuSet::to_vec)
            .unwrap_or_default();
        let blocking = if !blocking_cpus.is_empty() {
            blocking_cpus.to_vec()
        } else {
            loops.first().cloned().unwrap_or_default()
        };
        let cpus = CpuPlan {
            loops,
            compute,
            transport,
            engine_host: Vec::new(),
            blocking,
        };
        Ok(Self {
            names: names.into_iter().map(str::to_owned).collect(),
            cpus: Some(cpus),
            workers,
            extra_threads: options.extra_threads,
            round: options.round,
            stats: options.stats,
            spin: options.spin,
            router_spin: options.router_spin,
        })
    }
    pub fn report(&self, runtime: &Runtime) {
        if !self.stats {
            return;
        }
        for lp in runtime.stats().loops {
            if let Some(h) = lp.latency {
                let busy = lp.busy.as_secs_f64() / (lp.busy + lp.sleeping).as_secs_f64().max(1e-9);
                let hit = (lp.spins != 0).then(|| lp.spin_hits as f64 / lp.spins as f64);
                eprintln!(
                    "keel-runtime {} busy={:.2}% spin_hit={hit:?} round_yields={} remote_yields={} p99(wake={:?},ready={:?},callback={:?},timer_overshoot={:?},round={:?},io_gap={:?})",
                    lp.name,
                    busy * 100.0,
                    lp.time_yields,
                    lp.remote_yields,
                    h.wake.percentile(99.0),
                    h.ready.percentile(99.0),
                    h.callback.percentile(99.0),
                    h.timer_overshoot.percentile(99.0),
                    h.round.percentile(99.0),
                    h.io_poll_gap.percentile(99.0)
                );
            }
        }
    }

    pub fn transport(&self) -> Option<Vec<usize>> {
        self.cpus
            .as_ref()
            .map(|p| p.transport.clone())
            .filter(|c| !c.is_empty())
    }

    pub fn loop_config(&self, index: usize, current: bool) -> LoopConfig {
        let name = self.names[index].as_str();
        let mut lp = if current {
            LoopConfig::current(name)
        } else {
            LoopConfig::thread(name)
        };
        if let Some(plan) = &self.cpus {
            lp = lp.cpus(plan.loops[index].clone());
        }
        let spin = if name == "router-loop" {
            self.router_spin.or(self.spin)
        } else {
            self.spin
        };
        if let Some(window) = spin {
            lp = lp.spin(window);
        }
        if let Some(round) = self.round {
            lp = lp.round_budget(round);
        }
        lp.latency_stats(self.stats)
    }

    pub fn runtime(&self) -> Result<Runtime, String> {
        let mut builder = Runtime::builder();
        for index in 0..self.names.len() {
            builder = builder.add_loop(self.loop_config(index, false));
        }
        if let Some(plan) = &self.cpus {
            builder = builder.cpu_plan(plan.clone());
        }
        builder.build().map_err(|e| format!("build runtime: {e}"))
    }

    pub fn pool(&self, decode: bool) -> Result<Pool, String> {
        let masks = self
            .cpus
            .as_ref()
            .map(|p| &p.compute)
            .filter(|m| !m.is_empty());
        let compute_set = masks.map(|masks| {
            let mut all: Vec<usize> = masks.iter().flatten().copied().collect();
            all.sort_unstable();
            all.dedup();
            all
        });
        let permits = compute_set
            .as_ref()
            .map_or(self.workers, |cpus| self.workers.min(cpus.len()));
        let mut cfg = PoolConfig {
            threads: self
                .workers
                .checked_add(self.extra_threads)
                .ok_or("worker count overflow")?,
            lanes: serving_lanes(permits, decode),
            ..PoolConfig::default()
        };
        let pool = if self.extra_threads > 0 {
            cfg.cpus = compute_set;
            Pool::with_parallelism(cfg, permits)
        } else if let Some(masks) = masks {
            Pool::with_worker_cpus_and_parallelism(cfg, masks.clone(), permits)
        } else {
            Pool::new(cfg)
        };
        pool.map_err(|e| format!("create compute pool: {e}"))
    }

    /// Prefer spare blocking CPUs, or share the managed host worker set.
    /// Keep serialization off dedicated service and engine loops.
    pub fn observation_scope(&self) -> Result<EngineScope, String> {
        let Some(plan) = self.cpus.as_ref() else {
            return Ok(EngineScope(None, std::marker::PhantomData));
        };
        let mut cpus: Vec<_> = plan
            .blocking
            .iter()
            .copied()
            .filter(|id| {
                !plan
                    .loops
                    .iter()
                    .chain(&plan.compute)
                    .any(|set| set.contains(id))
            })
            .collect();
        if cpus.is_empty()
            && plan
                .blocking
                .iter()
                .any(|id| plan.loops.iter().any(|set| set.contains(id)))
        {
            cpus.extend(plan.compute.iter().flatten().copied());
        }
        cpus.sort_unstable();
        cpus.dedup();
        if cpus.is_empty() {
            return Ok(EngineScope(None, std::marker::PhantomData));
        }
        let restore = EngineScope(
            Some(cpu::thread_affinity().map_err(|e| e.to_string())?),
            std::marker::PhantomData,
        );
        cpu::set_thread_affinity(&cpus).map_err(|e| format!("bind recorder: {e}"))?;
        Ok(restore)
    }

    /// Child processes and mock slave threads inherit the launching thread's mask.
    pub fn engine_scope(&self) -> Result<EngineScope, String> {
        let Some(mask) = self.cpus.as_ref().and_then(|plan| plan.engine_host.first()) else {
            return Ok(EngineScope(None, std::marker::PhantomData));
        };
        let restore = EngineScope(
            Some(cpu::thread_affinity().map_err(|e| e.to_string())?),
            std::marker::PhantomData,
        );
        cpu::set_thread_affinity(mask).map_err(|e| format!("bind engine host: {e}"))?;
        Ok(restore)
    }
}

pub struct EngineScope(Option<Vec<usize>>, std::marker::PhantomData<*mut ()>);

impl Drop for EngineScope {
    fn drop(&mut self) {
        if let Some(mask) = &self.0
            && let Err(e) = cpu::set_thread_affinity(mask)
        {
            eprintln!("keel-node: failed to restore service CPU affinity: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_multithread::{Pool, PoolConfig};

    #[cfg(target_os = "linux")]
    #[test]
    fn a_single_compute_cpu_caps_workers_and_preserves_all_lanes() {
        let id = cpu::thread_affinity().unwrap()[0];
        let cpus = CpuSet::new([id, id]);
        for spare in [0, 2] {
            let exec = Execution::with_affinity_sets(
                vec!["node-loop"],
                4,
                ExecutionOptions {
                    extra_threads: spare,
                    ..Default::default()
                },
                vec![cpus.clone()],
                None,
                &cpus,
                &cpus,
            )
            .unwrap();
            let p = exec.pool(true).unwrap();
            assert_eq!(p.threads(), 4 + spare);
            assert_eq!(p.parallelism(), 1);
            assert_eq!(p.worker_cpus(), Some([id].as_slice()));
            let permit = p
                .acquire_external(std::time::Instant::now() + Duration::from_secs(1), || false)
                .unwrap();
            let stream = p
                .group(&p.lane("stream").unwrap())
                .spawn(cpu::thread_affinity);
            assert!(!stream.is_finished());
            drop(permit);
            assert_eq!(stream.join().unwrap().unwrap(), vec![id]);
            for lane in p.lanes() {
                p.group(lane).spawn(|| ()).join().unwrap();
            }
        }
    }

    #[test]
    fn stream_has_a_worker_under_preprocessing_and_media_load() {
        use std::sync::mpsc;
        let pool = Pool::new(PoolConfig {
            threads: 4,
            lanes: serving_lanes(4, true),
            ..PoolConfig::default()
        })
        .unwrap();
        let timeout = Duration::from_secs(3);
        let (entered, started) = mpsc::channel();
        let mut holds = Vec::new();
        let mut tasks = Vec::new();
        for name in ["media", "media", "preprocess", "media", "preprocess"] {
            let (release, wait) = mpsc::channel::<()>();
            holds.push(release);
            let entered = entered.clone();
            tasks.push(pool.group(&pool.lane(name).unwrap()).spawn(move || {
                entered.send(()).unwrap();
                let _ = wait.recv_timeout(timeout);
            }));
        }
        for _ in 0..3 {
            started.recv_timeout(timeout).unwrap();
        }
        let (tx, rx) = mpsc::channel();
        let output = pool
            .group(&pool.lane("stream").unwrap())
            .spawn(move || tx.send(()).unwrap());
        rx.recv_timeout(Duration::from_secs(1))
            .expect("output stalled behind input");
        output.join().unwrap();
        assert!(pool.stats().lane("media").unwrap().running <= 2);
        drop(holds);
        for task in tasks {
            task.join().unwrap();
        }
        for (threads, decode) in [(1, true), (2, false)] {
            let pool = Pool::new(PoolConfig {
                threads,
                lanes: serving_lanes(threads, decode),
                ..PoolConfig::default()
            })
            .unwrap();
            for lane in pool.lanes() {
                pool.group(lane).spawn(|| ()).join().unwrap();
            }
        }
    }
}
