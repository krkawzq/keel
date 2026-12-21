//! Opt-in Linux test with the serving tokenizer and compiler. No model weights
//! or engine are loaded. The only subprocesses are the compiler and a fault stub.
#![cfg(all(target_os = "linux", feature = "deepseek_v41"))]

use std::{
    env, fs,
    path::Path,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use keel_gateway::{
    MediaStash, PreprocessHandler, PreprocessInput, PreprocessOutcome, preprocess::PreprocessStep,
};
use keel_link::{EndpointOpts, Link, LinkConfig};
use keel_models::deepseek_v41::{
    DeepseekV41, Policy, serving_codec::deepseek_v41_full_cache_domain,
};
use keel_multithread::{Group, Pool, Task};
use keel_node::execution::{Execution, ExecutionOptions};
use keel_preprocess::{
    PoolConfig, PreprocessConfig,
    worker::{Worker, WorkerHost, WorkerOptions},
};
use keel_protocol::{ErrorKind, Surface};
use keel_router::{
    IngressReturn, NodeId, PreprocessClusterView, PreprocessDecision, PreprocessHint,
    PreprocessPolicy, PreprocessWorkerState, ReqId, TierId,
    defaults::LeastLoadedPreprocess,
    wire::{PreprocessLoadReport, PreprocessWorkerInfo},
};
use keel_runtime::{
    affinity::CpuSet,
    cpu::{set_thread_affinity, thread_affinity},
};
use keel_transport::{Fabric, FabricConfig};

fn request(model: &str, id: u64) -> PreprocessInput {
    PreprocessInput {
        trace_id: id.into(),
        key_hints: Default::default(),
        req_id: ReqId(id),
        surface: Surface::Chat,
        headers: Vec::new(),
        body: serde_json::to_vec(&serde_json::json!({
            "model": model,
            "messages": [{"role":"user","content":"Return a JSON object"}],
            "thinking": {"type":"disabled"},
            "response_format": {"type":"json_object"},
            "max_tokens": 32,
        }))
        .unwrap(),
        tier: TierId::new("fast"),
        priority: 0,
        tenant: Vec::new(),
        billing: Default::default(),
        ingress: IngressReturn {
            proc_name: "gw".into(),
            ep_id: 1,
            link_addr: None,
        },
    }
}

fn assert_mask(path: &Path, mask: &CpuSet) {
    let status = fs::read_to_string(path.join("status")).unwrap();
    let allowed = status
        .lines()
        .find_map(|s| s.strip_prefix("Cpus_allowed_list:"))
        .unwrap();
    assert_eq!(
        CpuSet::parse_cpulist(allowed.trim()).unwrap(),
        *mask,
        "{path:?}"
    );
}

fn check_helpers(mask: &CpuSet, expected: usize) -> Vec<u32> {
    let mut children = Vec::new();
    for task in fs::read_dir("/proc/self/task").unwrap() {
        let task = task.unwrap().path();
        if !fs::read_to_string(task.join("comm"))
            .unwrap_or_default()
            .starts_with("keel-compile-")
        {
            continue;
        }
        assert_mask(&task, mask);
        let pids = fs::read_to_string(task.join("children")).unwrap();
        let pid: u32 = pids.trim().parse().expect("one process per supervisor");
        assert_mask(Path::new(&format!("/proc/{pid}")), mask);
        children.push(pid);
    }
    assert_eq!(children.len(), expected);
    children
}

fn wait_for(reason: &str, mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !condition() {
        assert!(Instant::now() < deadline, "{reason}");
        thread::sleep(Duration::from_millis(2));
    }
}

// Keep a healthy peer available and give the local worker the usual
// preference for small requests. Only its real heartbeat changes.
fn choose(info: &PreprocessWorkerInfo, load: PreprocessLoadReport) -> PreprocessDecision {
    let local = PreprocessWorkerState {
        node_id: NodeId(1),
        proc_name: "local".into(),
        ep_name: info.ep_name.clone(),
        models: info.models.clone(),
        cpu_cores: info.cpu_cores,
        stash_capacity_bytes: info.stash_capacity_bytes,
        load,
        dispatch: Default::default(),
        healthy: true,
        draining: false,
    };
    let peer = PreprocessWorkerState {
        node_id: NodeId(2),
        proc_name: "peer".into(),
        load: Default::default(),
        ..local.clone()
    };
    LeastLoadedPreprocess::default().pick_preprocess(
        &PreprocessHint {
            tier: &TierId::new("fast"),
            model_id: Some(&info.models[0]),
            body_bytes: 1024,
            has_media_hint: false,
            affinity_key: None,
            gateway_proc: "local",
        },
        &PreprocessClusterView {
            workers: &[&local, &peer],
        },
    )
}

fn submit(
    worker: &Worker<DeepseekV41>,
    pool: &Pool,
    id: u64,
) -> (Group, Task<Result<(), keel_gateway::PreprocessError>>) {
    let group = pool.group(&pool.lane("preprocess").unwrap());
    let handler = worker.handler.clone();
    let input = request(&worker.info.models[0], id);
    let task = group.spawn(move || {
        let outcome = handler.preprocess(input, &MediaStash::new(1 << 20), "compiler-test")?;
        let release = outcome.program_release().expect("published reference");
        let PreprocessOutcome::Job(job) = outcome else {
            panic!("expected job")
        };
        assert!(job.engine_extra.has_compiled_constraint());
        handler.release_program(release.req_id, release.trace_id);
        Ok(())
    });
    (group, task)
}

fn check_stalled_compiler(
    worker: &Worker<DeepseekV41>,
    pool: &Pool,
    mask: &CpuSet,
    initial: Vec<u32>,
) {
    let stats = || worker.handler.compiler_stats().unwrap();
    let (first, one) = submit(worker, pool, 1);
    wait_for("compiler charge", || pool.stats().external_running == 1);
    let (last, two) = submit(worker, pool, 2);
    wait_for("coalesced declaration", || stats().coalesced == 1);
    wait_for("compiler pressure in heartbeat", || {
        let report = (worker.load)();
        let p = report.pressure;
        p.compiler_workers == 1
            && p.compiler_running == 1
            && p.cpu_busy_permille >= 333
            && choose(&worker.info, report) == PreprocessDecision::UseWorker(NodeId(2))
    });
    let stream = pool
        .group(&pool.lane("stream").unwrap())
        .spawn(thread_affinity);
    wait_for("stream during stalled compilation", || stream.is_finished());
    assert_eq!(stream.join().unwrap().unwrap(), mask.to_vec());
    first.cancel();
    wait_for("first cancellation", || one.is_finished());
    assert_eq!(one.join().unwrap().unwrap_err().kind, ErrorKind::Cancelled);
    assert_eq!(stats().running, 1);
    assert_eq!(stats().restart_attempts, 0);
    last.cancel();
    wait_for("last cancellation", || two.is_finished());
    assert_eq!(two.join().unwrap().unwrap_err().kind, ErrorKind::Cancelled);
    wait_for("compiler restart in heartbeat", || {
        (worker.load)().pressure.compiler_recovering == 1
    });
    let deadline = Instant::now() + Duration::from_secs(90);
    while stats().restart_attempts == 0 || stats().idle != 1 {
        assert!(Instant::now() < deadline, "compiler recovery {:?}", stats());
        thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(stats().cancelled, 1);
    assert_eq!(stats().restart_attempts, 1);
    assert_ne!(check_helpers(mask, 1), initial);
}

fn check_pending_publication(worker: &Worker<DeepseekV41>, pool: &Pool) {
    let stats = || worker.handler.compiler_stats().unwrap();
    // A second request can start while the loop is still scheduling
    // publication of a finished program on the shared compute lane.
    let group = pool.group(&pool.lane("preprocess").unwrap());
    let rt = keel_runtime::Runtime::current_thread().unwrap();
    let handler = worker.handler.clone();
    let input = request(&worker.info.models[0], 10);
    let finish = rt
        .block_on(keel_runtime::LoopId(0), async {
            let step = group
                .spawn(move || {
                    handler.start_preprocess(
                        input,
                        Arc::new(MediaStash::new(1 << 20)),
                        Arc::new("compiler-test".into()),
                        Arc::new("pp".into()),
                        None,
                    )
                })
                .await
                .unwrap()
                .unwrap();
            let PreprocessStep::Wait(wait) = step else {
                panic!("expected deferred publication")
            };
            wait.await
        })
        .unwrap();
    assert_eq!(stats().compiled, 1);
    let (_group, task) = submit(worker, pool, 11);
    task.join().unwrap().unwrap();
    let outcome = group.spawn(finish).join().unwrap().unwrap();
    let release = outcome.program_release().expect("deferred reference");
    worker
        .handler
        .release_program(release.req_id, release.trace_id);
    assert_eq!(
        stats().compiled,
        1,
        "reuse the staged program before publication"
    );
}

fn exercise(
    model: &Arc<DeepseekV41>,
    mut config: PoolConfig,
    mask: CpuSet,
    threads: usize,
    fault: bool,
) {
    let started = Instant::now();
    let control = CpuSet::new(thread_affinity().unwrap());
    let execution = Execution::with_affinity_sets(
        vec!["control"],
        threads,
        ExecutionOptions::default(),
        vec![control.clone()],
        Some(&control),
        &mask,
        &control,
    )
    .unwrap();
    let pool = execution.pool(true).unwrap();
    let fabric = Fabric::new(FabricConfig {
        io: None,
        cuda: None,
        rdma: None,
        ..Default::default()
    })
    .unwrap();
    let peer = format!("loopback:{}", fabric.name());
    let link = Link::new_runtime(LinkConfig {
        name: "compiler-test".into(),
        ..Default::default()
    })
    .unwrap();
    let ep = link.endpoint("router", EndpointOpts::default()).unwrap();
    let marker = env::temp_dir().join(format!("keel-compiler-stall-{}", std::process::id()));
    if fault {
        // Only the initial child stalls after readiness. The replacement
        // execs the real compiler so recovery requires a valid publication.
        fs::create_dir(&marker).unwrap();
        config.command.splice(..0, [
            "/bin/bash".into(), "-c".into(),
            r#"if rmdir "$1" 2>/dev/null; then printf KCP1; exec sleep 90; fi; shift; exec "$@""#.into(),
            "stall".into(), marker.to_str().unwrap().into(),
        ]);
    }
    let helpers = config.workers;
    let worker = WorkerOptions {
        admission: Default::default(),
        ep: "pp",
        stash_bytes: 2 << 30,
        chunk_bytes: 0,
        threads,
        chunk_fetch_timeout: Duration::from_millis(50),
        sync: Default::default(),
        config: PreprocessConfig {
            constraint_pool: Some(config),
            ..Default::default()
        },
    }
    .build(
        model,
        deepseek_v41_full_cache_domain(0x41, 64),
        WorkerHost {
            link: &link,
            router: ep.addr(),
            advertised: None,
            transport: Some((&fabric, &peer)),
            pool: &pool,
        },
        |s| s,
    )
    .unwrap();
    assert_eq!(worker.info.cpu_cores as usize, threads.min(mask.len()));
    let initial = check_helpers(&mask, helpers);
    if fault {
        check_stalled_compiler(&worker, &pool, &mask, initial);
    }
    if threads == 1 {
        check_pending_publication(&worker, &pool);
    }
    let stats = || worker.handler.compiler_stats().unwrap();
    let requests = if helpers > 1 { 32 } else { 1 };
    let jobs = (0..requests)
        .map(|id| submit(&worker, &pool, 100 + id))
        .collect::<Vec<_>>();
    for (_group, task) in jobs {
        task.join().unwrap().unwrap();
    }
    assert_eq!(stats().compiled, 1);
    wait_for("compiler idle in heartbeat", || {
        let report = (worker.load)();
        let p = report.pressure;
        p.compiler_workers == helpers as u32
            && p.compiler_running == 0
            && p.compiler_recovering == 0
            && p.compiler_queued == 0
            && choose(&worker.info, report) == PreprocessDecision::UseWorker(NodeId(1))
    });
    assert_eq!(stats().staged_bytes, 0);
    assert_eq!(pool.stats().external_running, 0);
    assert_eq!(CpuSet::new(thread_affinity().unwrap()), control);
    eprintln!(
        "compute={mask:?} threads={threads} fault={fault} elapsed={:?} stats={:?}",
        started.elapsed(),
        stats()
    );
}

#[test]
#[ignore = "requires a local DeepSeek-V4.1 checkpoint, compiler environment and Linux procfs"]
fn pooled_compiler_affinity_and_recovery() {
    let cpus = thread_affinity().unwrap();
    assert!(
        cpus.len() >= 4,
        "requires one control and three compute CPUs"
    );
    let path = env::var("KEEL_DEEPSEEK_V41_MODEL").unwrap();
    let model = Arc::new(DeepseekV41::load(Path::new(&path), Policy::default()).unwrap());
    let config = PoolConfig {
        command: vec![
            env::var("KEEL_VLLM_PYTHON").unwrap(),
            "-I".into(),
            "-m".into(),
            "vllm.keel.models.deepseek_v41.precompile".into(),
            "--model".into(),
            path,
            "--ready".into(),
        ],
        workers: 1,
        ..Default::default()
    };
    // Isolate affinity changes to a disposable thread.
    thread::spawn(move || {
        set_thread_affinity(&cpus[..1]).unwrap();
        exercise(
            &model,
            config.clone(),
            CpuSet::new(cpus[1..4].iter().copied()),
            3,
            true,
        );
        let width = 48.min(cpus.len() - 1);
        exercise(
            &model,
            PoolConfig {
                workers: 4,
                ..config.clone()
            },
            CpuSet::new(cpus[1..=width].iter().copied()),
            24,
            false,
        );
        exercise(&model, config, CpuSet::new([cpus[1]]), 1, false);
    })
    .join()
    .unwrap();
}
