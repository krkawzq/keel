use std::os::fd::AsRawFd;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use keel_engine::SessionDriver as EngineClient;
use keel_engine::{
    DefaultPolicy, Domain, KvPool, KvPoolSpec, Layouts, LocalCache, Notice, Output, Replica,
    ReplicaConfig, Request,
};
use keel_engine_protocol::{KvLayout, SamplingParams, SpawnConfig};
use keel_render::FinishReason;
use keel_transport::{Fabric, FabricConfig};
use parking_lot::Mutex;

#[derive(Default)]
struct CaptureOutput {
    state: Mutex<CaptureState>,
}

#[derive(Default)]
struct CaptureState {
    tokens: Vec<u32>,
    finish: Option<FinishReason>,
}

impl Output for CaptureOutput {
    fn append(&self, _epoch: u32, tokens: &[u32]) -> bool {
        self.state.lock().tokens.extend_from_slice(tokens);
        true
    }

    fn finish(&self, _epoch: u32, reason: FinishReason) -> bool {
        self.state.lock().finish = Some(reason);
        true
    }
}

fn wait_ready(replica: &Replica, timeout: Duration) {
    let mut pfd = libc::pollfd {
        fd: replica.wait_fd().as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    let ms = timeout.as_millis().min(i32::MAX as u128) as i32;
    // SAFETY: pfd points to a live pollfd.
    let _ = unsafe { libc::poll(&mut pfd, 1, ms) };
}

fn drive_until<T>(
    replica: &mut Replica,
    timeout: Duration,
    mut check: impl FnMut(&mut Replica, Vec<Notice>) -> Option<T>,
) -> T {
    let start = Instant::now();
    loop {
        replica.poll();
        let notices = replica.take_notices();
        if let Some(val) = check(replica, notices) {
            return val;
        }
        assert!(
            start.elapsed() < timeout,
            "replica timed out waiting for event"
        );
        wait_ready(replica, Duration::from_millis(10));
    }
}

#[path = "../../../tests/support/python.rs"]
mod python;
use python::resolve_vllm_keel_env;

fn spawn_python_engine(python_bin: &Path, vllm_keel_dir: &Path, args: &[&str]) -> EngineClient {
    let mut cfg = SpawnConfig::new(python_bin);
    cfg.args.push("-m".into());
    cfg.args.push("vllm.keel".into());
    for arg in args {
        cfg.args.push((*arg).into());
    }
    cfg.env.push((
        "PYTHONPATH".into(),
        vllm_keel_dir.to_string_lossy().into_owned(),
    ));
    EngineClient::spawn(cfg).expect("spawn Python vllm.keel slave")
}

fn make_request(
    id: u64,
    tokens: Vec<u32>,
    max_new: u32,
    stop_token_ids: Vec<u32>,
) -> (Request, Arc<CaptureOutput>) {
    let out = Arc::new(CaptureOutput::default());
    let req = Request {
        id,
        tokens,
        media: Vec::new(),
        sampling: SamplingParams {
            temperature: 0.0,
            seed: 42 + id,
            stop_token_ids,
            ..SamplingParams::default()
        },
        max_new_tokens: max_new,
        priority: 0,
        tenant: b"tenant-py".to_vec(),
        extra: Vec::new(),
        top_logprobs: None,
        output: out.clone(),
    };
    (req, out)
}

#[test]
fn rust_master_python_dummy_layer_major_e2e() {
    let Some((python_bin, vllm_keel_dir)) = resolve_vllm_keel_env() else {
        return;
    };

    let mut client = spawn_python_engine(
        &python_bin,
        &vllm_keel_dir,
        &[
            "--model-impl",
            "dummy",
            "--layout",
            "layer_major",
            "--page-tokens",
            "4",
            "--max-seqs",
            "8",
            "--max-batch-tokens",
            "128",
            "--slot-bytes",
            "256",
            "--available-kv-bytes",
            "16384",
        ],
    );

    assert_eq!(client.capabilities().engine_name, "dummy");
    assert_eq!(
        client.capabilities().kv_kinds[0].ranks[0].layout,
        KvLayout::LayerMajor
    );

    let fabric = Fabric::new(FabricConfig::default()).expect("fabric");
    let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
    let layouts = Arc::new(Layouts::default());

    let kv_pool = KvPool::alloc_and_attach(
        &fabric,
        cache.as_ref(),
        &layouts,
        &mut client,
        &KvPoolSpec {
            every_page_slots: 0,
            memory: keel_engine::MemoryPolicy {
                kv_cap: Some(16384),
                ..Default::default()
            },
            ..KvPoolSpec::default()
        },
    )
    .expect("alloc & attach LayerMajor KV pool + Prepare");
    assert_eq!(kv_pool.every_page_slots(), 32);

    let mut replica = Replica::open(
        client,
        kv_pool,
        cache,
        fabric,
        layouts,
        Box::new(DefaultPolicy {
            lookahead: true,
            ..Default::default()
        }),
        ReplicaConfig::default(),
    )
    .expect("open replica");

    // Request 1: 8-token prompt (2 pages) -> generate 6 tokens via lookahead decode.
    let prompt = vec![10, 11, 12, 13, 14, 15, 16, 17];
    let (req1, out1) = make_request(1, prompt.clone(), 6, Vec::new());
    replica.submit(req1).expect("submit req1");
    let outputs1 = drive_until(&mut replica, Duration::from_secs(10), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished { id: 1, outputs, .. } => Some(outputs),
            Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
            _ => None,
        })
    });
    assert_eq!(outputs1, 6);
    assert_eq!(out1.state.lock().tokens.len(), 6);
    assert_eq!(out1.state.lock().finish, Some(FinishReason::Length));

    // Request 2: shares 8-token prefix + 2 new tokens -> must hit 2 sealed physical pages.
    let mut prompt2 = prompt;
    prompt2.extend_from_slice(&[18, 19]);
    let (req2, out2) = make_request(2, prompt2, 4, Vec::new());
    replica.submit(req2).expect("submit req2");
    let usage2 = drive_until(&mut replica, Duration::from_secs(10), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished { id: 2, usage, .. } => Some(usage),
            Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
            _ => None,
        })
    });
    assert_eq!(out2.state.lock().tokens.len(), 4);
    assert!(
        usage2.hit >= 2,
        "expected >= 2 physical prefix hits across Rust<->Python, got {:?}",
        usage2
    );

    // Request 3 & 4: verify stop_token_ids wire format crosses Rust -> Python accurately.
    let short_prompt = vec![50, 51, 52];
    let (req3, out3) = make_request(3, short_prompt.clone(), 6, Vec::new());
    replica.submit(req3).expect("submit req3");
    drive_until(&mut replica, Duration::from_secs(10), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished { id: 3, .. } => Some(()),
            Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
            _ => None,
        })
    });
    let baseline = out3.state.lock().tokens.clone();
    assert_eq!(baseline.len(), 6);

    let stop_tok = baseline[2];
    let (mut req4, out4) = make_request(4, short_prompt, 10, vec![stop_tok]);
    req4.sampling.seed = 42 + 3; // match req3's RNG stream
    replica.submit(req4).expect("submit req4");
    let reason4 = drive_until(&mut replica, Duration::from_secs(10), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished { id: 4, reason, .. } => Some(reason),
            Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
            _ => None,
        })
    });
    assert_eq!(reason4, FinishReason::Stop);
    assert_eq!(out4.state.lock().tokens, baseline[..3]);
}

#[test]
fn rust_master_python_byte_pages_resume_an_unaligned_frontier() {
    let Some((python, repo)) = resolve_vllm_keel_env() else {
        return;
    };
    let mut client = spawn_python_engine(
        &python,
        &repo,
        &[
            "--model-impl",
            "dummy",
            "--layout",
            "slot_major",
            "--page-tokens",
            "4",
            "--slot-bytes",
            "128",
            "--config-json",
            r#"{"variable_pages":true,"variable_frontier":true,"reusable_frontier":true,"has_boundary":false}"#,
        ],
    );
    let fabric = Fabric::new(FabricConfig::default()).unwrap();
    let layouts = Arc::new(Layouts::default());
    let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
    let pool = KvPool::alloc_and_attach(
        &fabric,
        cache.as_ref(),
        &layouts,
        &mut client,
        &KvPoolSpec::default(),
    )
    .unwrap();
    let mut replica = Replica::open(
        client,
        pool,
        cache.clone(),
        fabric,
        layouts,
        Box::new(DefaultPolicy::default()),
        ReplicaConfig::default(),
    )
    .unwrap();
    let prompt = vec![1, 2, 3, 4, 5, 6];
    let (req, _) = make_request(1, prompt.clone(), 3, vec![]);
    replica.prefill(req).unwrap();
    let handoff = drive_until(&mut replica, Duration::from_secs(8), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Handoff { handoff, .. } => Some(handoff),
            Notice::Failed { error, .. } => panic!("{error}"),
            Notice::Dead { reason, .. } => panic!("{reason:?}"),
            _ => None,
        })
    });
    assert_eq!(handoff.tail_pages.len(), 1);
    assert!(handoff.state_slots[0].1.span.unwrap().len > 0);
    drop(handoff);
    let run = |replica: &mut Replica, tenant: &[u8], id: u64| {
        let (mut req, out) = make_request(id, (1..=9).collect(), 4, vec![]);
        req.tenant = tenant.to_vec();
        req.sampling.seed = 79;
        replica.submit(req).unwrap();
        drive_until(replica, Duration::from_secs(8), |_, notices| {
            notices.into_iter().find_map(|n| match n {
                Notice::Finished { .. } => Some(()),
                Notice::Failed { error, .. } => panic!("{error}"),
                Notice::Dead { reason, .. } => panic!("{reason:?}"),
                _ => None,
            })
        });
        out.state.lock().tokens.clone()
    };
    let fork = run(&mut replica, b"tenant-py", 2);
    assert_eq!(cache.checkpoint_grants(), 1);
    assert_eq!(fork, run(&mut replica, b"cold", 3));
    assert_eq!(cache.checkpoint_grants(), 1);
    cache.check_invariants().unwrap();
    replica.shutdown(false);
}

#[test]
fn rust_master_python_native_and_exported_step_match() {
    use keel_engine::{
        Admission, Command, EngineSession, PollBudget, ReplicaRuntime, RequestReplica, RestartMode,
        select_plan,
    };
    use keel_engine_protocol::{BackingOwnership, EngineClient as Wire};
    let Some((python, repo)) = resolve_vllm_keel_env() else {
        return;
    };
    for owner in ["request", "step"] {
        let mut cfg = SpawnConfig::new(&python);
        cfg.args = vec![
            "-m".into(),
            "vllm.keel".into(),
            "--model-impl".into(),
            "dummy".into(),
            "--config-json".into(),
            serde_json::json!({"owner":owner,"forced_tokens":[41,42,43],"export_slots":16})
                .to_string(),
        ];
        cfg.env
            .push(("PYTHONPATH".into(), repo.to_string_lossy().into_owned()));
        let wire = Wire::spawn(cfg, false).unwrap();
        let mut plan = select_plan(
            wire.offer(),
            wire.offer().execution_options[0].owner(),
            RestartMode::Disabled,
        )
        .unwrap();
        if owner == "step" {
            plan.backing = wire
                .offer()
                .backing_options
                .iter()
                .find(|x| x.ownership == BackingOwnership::EngineExport)
                .unwrap()
                .clone();
        }
        let fabric = Fabric::new(Default::default()).unwrap();
        let layouts = Arc::new(Layouts::default());
        let session = EngineSession::bind(
            wire,
            plan,
            &fabric,
            &layouts,
            None,
            &KvPoolSpec {
                every_page_slots: 16,
                ..Default::default()
            },
        )
        .unwrap();
        let mut runtime: Box<dyn ReplicaRuntime> = if owner == "step" {
            Box::new(
                session
                    .into_step(
                        fabric,
                        layouts,
                        Box::new(DefaultPolicy::default()),
                        ReplicaConfig::default(),
                    )
                    .unwrap(),
            )
        } else {
            Box::new(RequestReplica::new(session).unwrap())
        };
        let (mut req, out) = make_request(44, vec![1, 2, 3], 3, vec![42]);
        req.top_logprobs = Some(1);
        runtime
            .try_accept(Command::Admit(Box::new(Admission::local(req))))
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(8);
        let mut notices = vec![];
        while !notices.iter().any(|n| matches!(n, Notice::Retired(_))) {
            runtime.poll(PollBudget::default(), &mut notices);
            assert!(Instant::now() < deadline, "{owner} {notices:?}");
            std::thread::yield_now();
        }
        let log = out.state.lock();
        assert_eq!(log.tokens, [41, 42], "{owner}: {notices:?}");
        assert_eq!(log.finish, Some(FinishReason::Stop));
    }
}

#[test]
fn full_event_ring_drains_during_python_shutdown() {
    use keel_engine::{EngineSession, RestartMode};
    use keel_engine_protocol::{
        RingCommand, RingEvent, SchedulerOwner, SlotOp, SlotRef, StepSubmit, Ticket,
    };

    let Some((python, repo)) = resolve_vllm_keel_env() else {
        return;
    };
    let mut cfg = SpawnConfig::new(python);
    cfg.args = [
        "-m",
        "vllm.keel",
        "--model-impl",
        "dummy",
        "--config-json",
        r#"{"max_queue_depth":300}"#,
    ]
    .map(String::from)
    .into();
    cfg.env
        .push(("PYTHONPATH".into(), repo.to_string_lossy().into_owned()));
    cfg.client.local_limits.max_unretired_tickets = 300;
    cfg.client.evt_ring_bytes = 4096;
    cfg.client.control_timeout = Duration::from_secs(5);
    let fabric = Fabric::new(Default::default()).unwrap();
    let layouts = Arc::new(Layouts::default());
    let mut session = EngineSession::launch(
        cfg,
        SchedulerOwner::Step,
        RestartMode::Disabled,
        &fabric,
        &layouts,
        None,
        &KvPoolSpec {
            every_page_slots: 16,
            ..Default::default()
        },
    )
    .unwrap();
    let client = &mut session.client;
    for id in 1..=300 {
        let cmd = RingCommand::StepSubmit(StepSubmit {
            ticket: Ticket(id),
            ops: vec![SlotOp::Release {
                slot_ref: SlotRef {
                    slot: 0,
                    generation: 1,
                },
                flags: 0,
            }],
            step: None,
            ext: vec![],
        });
        client.submit_command(&cmd).unwrap();
        assert!(matches!(
            client.submit_command(&cmd),
            Err(keel_engine_protocol::SubmitError::Invalid(_))
        ));
    }
    client.health().unwrap();
    client.shutdown(true).unwrap();
    let mut completed = Vec::new();
    while client.poll_events(&mut completed, 7).unwrap() {}
    assert!(
        completed
            .iter()
            .map(|e| match e {
                RingEvent::StepDone(d) => d.ticket,
                _ => panic!("unexpected event {e:?}"),
            })
            .eq((1..=300).map(Ticket))
    );
    assert!(!client.has_pending_tickets());
}
