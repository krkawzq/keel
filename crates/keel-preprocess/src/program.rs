//! Admission of compiled programs between prompt assembly and Router submission.
use super::*;
use keel_constraints::{
    compiler::{CompileError, CompilerHost},
    pool::{Compilation, ProgramError, ProgramLease, ProgramPool},
};
use parking_lot::Mutex;
use std::{
    collections::{BTreeSet, HashMap},
    time::Instant,
};

type Owner = (u64, u128);
const MAX_LEASES: usize = 65536;

#[derive(Default)]
struct Leases {
    active: HashMap<Owner, (Instant, ProgramLease)>,
    expiry: BTreeSet<(Instant, Owner)>,
}

/// Keep launch settings on the host. The mask comes from the actual worker
/// plan, including scaled-down and user-specified CPU sets.
struct ComputeHost(Pool);

impl CompilerHost for ComputeHost {
    fn bind_supervisor(&self) -> Result<Option<&[usize]>, String> {
        let cpus = self.0.worker_cpus();
        if let Some(mask) = cpus {
            keel_runtime::cpu::set_thread_affinity(mask)
                .map_err(|e| format!("pin compiler supervisor to preprocessing CPUs: {e}"))?;
        }
        Ok(cpus)
    }

    fn acquire(&self, deadline: Instant, cancelled: &dyn Fn() -> bool) -> Option<Box<dyn Send>> {
        // External scheduling is opt-in for embedder-defined schedulers.
        if !self.0.supports_external() {
            return Some(Box::new(()));
        }
        self.0
            .acquire_external(deadline, cancelled)
            .map(|p| Box::new(p) as Box<dyn Send>)
    }
}

pub(super) struct Programs {
    pub(super) pool: Arc<ProgramPool>,
    ttl: Duration,
    timeout: Duration,
    leases: Mutex<Leases>,
}

fn error(err: ProgramError) -> ApiError {
    use CompileError::*;
    match err {
        ProgramError::Invalid | ProgramError::Compile(Rejected) => ApiError::bad_request(
            "constraint_rejected",
            "constraint failed compilation or exceeded the compiler limits",
        ),
        ProgramError::Compile(Busy) | ProgramError::Publication => ApiError::overloaded(
            "constraint_pool_full",
            "constraint compiler or program store is busy",
        ),
        ProgramError::Compile(Timeout) => ApiError::timeout(
            "constraint_compile_timeout",
            "constraint compilation exceeded its deadline",
        ),
        ProgramError::Compile(Failed) => ApiError::unavailable(
            "constraint_compiler_unavailable",
            "constraint compiler is unavailable",
        ),
    }
}

impl Programs {
    pub(super) fn new(
        config: &PoolConfig,
        fabric: Arc<keel_transport::Fabric>,
        addr: &str,
        workers: &Pool,
    ) -> Result<Arc<Self>, String> {
        let host = Arc::new(ComputeHost(workers.clone()));
        // A caller on a one-slot pool must not hold the helper's startup credit.
        let pool = keel_multithread::blocking(|| {
            ProgramPool::with_host(config, fabric, addr, Some(host))
        })?;
        Ok(Arc::new(Self {
            pool: Arc::new(pool),
            timeout: Duration::from_millis(config.timeout_ms),
            ttl: Duration::from_millis(config.retention_ms),
            leases: Mutex::default(),
        }))
    }

    fn retain(&self, owner: Owner, lease: ProgramLease) -> Result<(), ApiError> {
        let now = Instant::now();
        let mut leases = self.leases.lock();
        for _ in 0..64 {
            let Some(&(expires, key)) = leases.expiry.first() else {
                break;
            };
            if expires > now {
                break;
            }
            leases.expiry.pop_first();
            leases.active.remove(&key);
        }
        if leases.active.len() >= MAX_LEASES || leases.active.contains_key(&owner) {
            return Err(error(ProgramError::Publication));
        }
        leases.active.insert(owner, (now + self.ttl, lease));
        leases.expiry.insert((now + self.ttl, owner));
        Ok(())
    }

    pub(super) fn release(&self, req: ReqId, trace: u128) {
        let owner = (req.0, trace);
        let mut leases = self.leases.lock();
        if let Some((expiry, lease)) = leases.active.remove(&owner) {
            leases.expiry.remove(&(expiry, owner));
            drop(leases);
            drop(lease);
        }
    }

    fn stage(
        self: &Arc<Self>,
        outcome: PreprocessOutcome,
        stash: Arc<MediaStash>,
    ) -> Result<PreparedProgram, ApiError> {
        let mut prepared = PreparedProgram {
            outcome: Some(outcome),
            stash,
            owner: self.clone(),
            compilation: None,
            start: Instant::now(),
        };
        if let Some(PreprocessOutcome::Job(job)) = &prepared.outcome
            && job.engine_extra.has_constraint()
        {
            let compiled = self.pool.start(&job.engine_extra);
            prepared.compilation = Some(
                compiled
                    .map_err(error)?
                    .ok_or_else(|| error(ProgramError::Invalid))?,
            );
        }
        Ok(prepared)
    }

    pub(super) fn blocking(
        &self,
        outcome: PreprocessOutcome,
        stash: &MediaStash,
    ) -> Result<PreprocessOutcome, ApiError> {
        let PreprocessOutcome::Job(mut job) = outcome else {
            return Ok(outcome);
        };
        if job.engine_extra.has_constraint() {
            let mut guard = StashCleanupGuard::new(stash, job.req_id);
            guard.arm();
            let compilation = self.compile_blocking(&job.engine_extra)?;
            self.publish(&mut job, compilation)?;
            guard.disarm();
        }
        Ok(PreprocessOutcome::Job(job))
    }

    fn compile_blocking(&self, extra: &[u8]) -> Result<Compilation, ApiError> {
        let task = self
            .pool
            .start(extra)
            .map_err(error)?
            .ok_or_else(|| error(ProgramError::Invalid))?;
        // Hash, submit and publish under the worker permit. Only yield while
        // the external process owns the CPU and the caller cannot progress.
        keel_multithread::blocking(|| block_on_timeout(task.wait(), self.timeout)).map_err(|()| {
            if Group::current().is_some_and(|g| g.is_cancelled()) {
                ApiError::cancelled("constraint compilation cancelled")
            } else {
                error(CompileError::Timeout.into())
            }
        })
    }

    fn publish(&self, job: &mut PreprocessedJob, compilation: Compilation) -> Result<(), ApiError> {
        let (extra, lease) = compilation.publish().map_err(error)?;
        job.engine_extra = extra.into();
        self.retain((job.req_id.0, job.trace_id), lease)
    }

    pub(super) fn deferred(
        self: Arc<Self>,
        phase: PreprocessStep,
        stash: Arc<MediaStash>,
        group: Group,
    ) -> Result<PreprocessStep, ApiError> {
        let task = match phase {
            PreprocessStep::Ready(result) => {
                if !matches!(&result, PreprocessOutcome::Job(j) if j.engine_extra.has_constraint())
                {
                    return Ok(PreprocessStep::Ready(result));
                }
                let ready = self.stage(result, stash)?;
                return Ok(PreprocessStep::Wait(Box::pin(ready.finish())));
            }
            PreprocessStep::Wait(task) => task,
        };
        Ok(PreprocessStep::Wait(Box::pin(async move {
            let assemble = task.await;
            let stage = group.spawn(move || self.stage(assemble()?, stash)).await;
            match stage.map_err(|e| tokenize_error(e.into())).and_then(|r| r) {
                Ok(ready) => ready.finish().await,
                Err(err) => Box::new(move || Err(err)) as PreprocessFinish,
            }
        })))
    }
}

// The deferred stage may be dropped after assembly but before the final
// worker closure runs. Until delivery, it owns all stashed media.
struct PreparedProgram {
    outcome: Option<PreprocessOutcome>,
    stash: Arc<MediaStash>,
    owner: Arc<Programs>,
    compilation: Option<Compilation>,
    start: Instant,
}

impl PreparedProgram {
    async fn finish(mut self) -> PreprocessFinish {
        if let Some(task) = self.compilation.take() {
            self.compilation = Some(task.wait().await);
        }
        Box::new(move || {
            if let Some(task) = self.compilation.take()
                && let Some(PreprocessOutcome::Job(job)) = &mut self.outcome
            {
                let result = self.owner.publish(job, task);
                let stats = self.owner.pool.stats();
                let elapsed = self.start.elapsed();
                keel_observability::observe("constraint_preprocess_seconds", elapsed.as_secs_f64());
                keel_observability::Event::new("preprocess", "constraint.program")
                    .req(job.req_id.0)
                    .trace(job.trace_id)
                    .duration("duration_us", elapsed)
                    .flag("ready", result.is_ok())
                    .num("running", stats.running as u64)
                    .num("queued", stats.queued as u64)
                    .num("recovering", stats.recovering as u64)
                    .num("coalesced", stats.coalesced)
                    .num("staged_bytes", stats.staged_bytes)
                    .num("compiled", stats.compiled)
                    .num("busy", stats.busy)
                    .detail()
                    .emit();
                result?;
            }
            Ok(self.outcome.take().expect("preprocessing result"))
        })
    }
}

impl Drop for PreparedProgram {
    fn drop(&mut self) {
        if let Some(PreprocessOutcome::Job(job)) = self.outcome.as_ref()
            && !job.media_blobs.is_empty()
        {
            self.stash.remove_req(job.req_id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_constraints::compiler::CompilerPool;
    use keel_multithread::{LaneConfig, PoolConfig as WorkerConfig};
    use keel_runtime::cpu::{set_thread_affinity, thread_affinity};
    use std::thread;

    fn config(script: &str) -> PoolConfig {
        PoolConfig {
            command: vec!["/bin/bash".into(), "-c".into(), script.into()],
            workers: 1,
            timeout_ms: 2_000,
            startup_ms: 3_000,
            ..Default::default()
        }
    }

    fn workers(cpu: Option<usize>) -> Pool {
        Pool::new(WorkerConfig {
            threads: 1,
            cpus: cpu.map(|cpu| vec![cpu]),
            lanes: vec![LaneConfig::new("preprocess")],
            ..Default::default()
        })
        .unwrap()
    }

    fn wait_for(mut condition: impl FnMut() -> bool) {
        let until = Instant::now() + Duration::from_secs(3);
        while !condition() {
            assert!(Instant::now() < until);
            thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn helper_restarts_on_the_compute_mask_while_control_thread_stays_isolated() {
        let allowed = thread_affinity().unwrap();
        let worker = *allowed.last().unwrap();
        let control = allowed[0];
        let pool = workers(Some(worker));
        let script = format!(
            r#"
            cpu=$(awk '/^Cpus_allowed_list:/ {{print $2}}' /proc/self/status)
            [[ $cpu == "{worker}" ]] || exit 2
            printf KCP1
            while IFS= read -r -N 2 frame; do
                [[ ${{frame:1}} != x ]] || exit 3
                printf '\1\0\0\0Z'
            done
        "#
        );
        let supervisor = pool.clone();
        thread::spawn(move || {
            set_thread_affinity(&[control]).unwrap();
            let compiler =
                CompilerPool::with_host(&config(&script), Some(Arc::new(ComputeHost(supervisor))))
                    .unwrap();
            assert_eq!(&*compiler.compile(b"a").unwrap(), b"Z");
            assert_eq!(compiler.compile(b"x"), Err(CompileError::Failed));
            wait_for(|| compiler.stats().idle == 1);
            assert_eq!(&*compiler.compile(b"a").unwrap(), b"Z");
            assert_eq!(thread_affinity().unwrap(), [control]);
        })
        .join()
        .unwrap();
        assert_eq!(pool.stats().external_running, 0);
    }

    #[test]
    fn one_worker_lends_its_cpu_during_warmup_and_synchronous_compilation() {
        use keel_engine_protocol::{
            ConstraintActivation, ConstraintFormat, StdConstraint, generation::GenerationOptions,
        };
        use keel_transport::{Fabric, FabricConfig};
        let pool = workers(None);
        let group = pool.group(&pool.lane("preprocess").unwrap());
        let execution = pool.clone();
        let task = group.spawn(move || {
            let fabric = Fabric::new(FabricConfig {
                io: None,
                cuda: None,
                ..Default::default()
            })
            .unwrap();
            let peer = format!("loopback:{}", fabric.name());
            let cfg = config(
                r#"
                printf KCP1
                head -c 36 >/dev/null
                printf '\1\0\0\0X'
                exec sleep 30
            "#,
            );
            let programs = Programs::new(&cfg, fabric, &peer, &execution).unwrap();
            let bytes = GenerationOptions {
                constraint: Some(StdConstraint {
                    format: ConstraintFormat::JsonObject,
                    activation: ConstraintActivation::Immediate,
                    payload: String::new(),
                    trigger_token_ids: Vec::new(),
                    bound_token_id: None,
                    fallback: None,
                    digest: [0; 16],
                }),
                ..Default::default()
            }
            .encode()
            .unwrap();
            let (encoded, _lease) = programs
                .compile_blocking(&bytes)
                .unwrap()
                .publish()
                .unwrap();
            assert!(
                GenerationOptions::decode(&encoded)
                    .unwrap()
                    .compiled
                    .is_some()
            );
            assert_eq!(execution.stats().computing_workers, 1);
        });
        task.join().unwrap();
        assert_eq!(pool.stats().external_running, 0);
    }

    #[test]
    fn warmup_waits_for_cpu_and_queued_timeout_does_not_write_to_the_helper() {
        let pool = workers(None);
        let reserve = || {
            pool.acquire_external(Instant::now() + Duration::from_secs(1), || false)
                .unwrap()
        };
        let permit = reserve();
        let host = Arc::new(ComputeHost(pool.clone()));
        let warmup = thread::spawn(move || {
            let mut cfg = config(
                r#"
                printf KCP1
                IFS= read -r -N 2 frame || exit 1
                [[ ${frame:1} == a ]] || exit 2
                printf '\1\0\0\0a'
                exec sleep 30
                "#,
            );
            cfg.timeout_ms = 250;
            CompilerPool::with_host(&cfg, Some(host)).unwrap()
        });
        wait_for(|| pool.stats().external_waiting == 1);
        drop(permit);
        let compiler = warmup.join().unwrap();
        let permit = reserve();
        assert_eq!(compiler.compile(b"x"), Err(CompileError::Timeout));
        wait_for(|| compiler.stats().idle == 1);
        drop(permit);
        assert_eq!(&*compiler.compile(b"a").unwrap(), b"a");
        assert_eq!(compiler.stats().restart_attempts, 0);
        assert_eq!(pool.stats().external_running, 0);
    }

    #[test]
    fn pressure_includes_cpu_wait_and_cancellation_keeps_the_warm_child() {
        let pool = workers(None);
        let compiler = CompilerPool::with_host(
            &config(
                r#"
            printf KCP1
            while IFS= read -r -N 2 frame; do
                [[ ${frame:1} == a ]] || exit 4
                printf '\1\0\0\0a'
            done
        "#,
            ),
            Some(Arc::new(ComputeHost(pool.clone()))),
        )
        .unwrap();
        let permit = pool
            .acquire_external(Instant::now() + Duration::from_secs(1), || false)
            .unwrap();
        let pending = compiler.start_compile(b"x");
        wait_for(|| pool.stats().external_waiting == 1);
        let stats = compiler.try_stats().unwrap();
        assert_eq!(
            (stats.workers, stats.running, stats.queued, stats.recovering),
            (1, 0, 1, 0)
        );
        drop(pending);
        wait_for(|| compiler.stats().idle == 1);
        drop(permit);
        assert_eq!(&*compiler.compile(b"a").unwrap(), b"a");
        assert_eq!(compiler.stats().restart_attempts, 0);
        assert_eq!(pool.stats().external_running, 0);
    }
}
