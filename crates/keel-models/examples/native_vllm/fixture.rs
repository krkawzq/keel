use super::*;
use keel_router::{
    ExecutionGroup, IncarnationId, MemberAssignment, MemberPlan, NodeId, Parallelism, ReplicaRole,
    TierId,
};

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

pub(super) fn fixture(member: u32) -> ReplicaPlan<NativeText> {
    let group = ExecutionGroup {
        name: "world".into(),
        epoch: 9,
        parallelism: Parallelism {
            tp: 2,
            pp: 2,
            dcp: 1,
            ..Default::default()
        },
        rendezvous: Some("192.0.2.1:29500".into()),
        collectives: Default::default(),
        members: (0..2)
            .map(|index| MemberPlan {
                node: NodeId(index + 1),
                incarnation: IncarnationId(1),
                devices: vec![(index * 2).to_string(), (index * 2 + 1).to_string()],
                ranks: vec![index * 2, index * 2 + 1],
            })
            .collect(),
    };
    ReplicaPlan {
        backend: Default::default(),
        speculation: None,
        checkpoint: "/models/test path".into(),
        model_id: "native-text".into(),
        role: ReplicaRole::Hybrid,
        tier: Some(TierId::new("default")),
        ep_name: "h0".into(),
        devices: group.members[member as usize].devices.clone(),
        execution: MemberAssignment { group, member },
        page_tokens: 64,
        max_seqs: 12,
        max_batch_tokens: 1024,
        available_kv_bytes: None,
        prefill_available_kv_bytes: None,
        decode_available_kv_bytes: None,
        handoff_slots: 0,
        enable_vision: false,
        vision: Default::default(),
        media_buffer_bytes: 0,
        dry_run: false,
        mock: false,
        no_draft: false,
        spec_width: 0,
        adaptive_spec_widths: Vec::new(),
        kv_backing: None,
        idle_gpu_utilization: None,
        hardware_idle_gpu_utilization: None,
        model_idle_gpu_utilization: None,
        prefill_chunk: 0,
        lookahead: true,
        reusable_frontier: false,
        startup_timeout: Duration::from_secs(120),
        cpu_affinity: None,
        rank_cpusets: Vec::new(),
        hardware_gpudirect: false,
        assigned_extra: Default::default(),
    }
}

#[test]
fn native_python_request_stream_isolated_by_tenant() {
    use keel_engine::{
        Admission, Command, EngineSession, Layouts, Notice, Output, PollBudget, ReplicaRuntime,
        Request, RequestReplica, RestartMode,
    };
    use keel_engine_protocol::SchedulerOwner;
    use keel_render::FinishReason;
    use keel_transport::Fabric;
    use parking_lot::Mutex;
    #[derive(Default)]
    struct Capture(Mutex<Vec<u32>>);
    impl Output for Capture {
        fn append(&self, _: u32, tokens: &[u32]) -> bool {
            self.0.lock().extend_from_slice(tokens);
            true
        }
        fn finish(&self, _: u32, reason: FinishReason) -> bool {
            assert_eq!(reason, FinishReason::Length);
            true
        }
    }
    let mut p = fixture(0);
    let sdk = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../python")
        .canonicalize()
        .unwrap();
    p.backend.hardware.keel_python_dir = Some(sdk);
    if let Some(bin) = std::env::var_os("KEEL_SDK_PYTHON") {
        p.backend.hardware.python_bin = bin.into();
    }
    let mut cfg = NativeText::request_spawn(&p).unwrap().unwrap();
    assert_eq!(cfg.args[..3], ["-m", "keel_engine", "--adapter"]);
    cfg.env.push(("PYTHONDONTWRITEBYTECODE".into(), "1".into()));
    cfg.args.splice(
        ..2,
        ["-c".to_owned(), include_str!("fake_llm.py").to_owned()],
    );
    let fabric = Fabric::new(Default::default()).unwrap();
    let session = EngineSession::launch(
        cfg,
        SchedulerOwner::Request,
        RestartMode::Disabled,
        &fabric,
        &Arc::new(Layouts::default()),
        None,
        &Default::default(),
    )
    .unwrap();
    let mut engine = RequestReplica::new(session).unwrap();
    for (i, tenant) in [vec![], vec![1], vec![2], vec![1]].into_iter().enumerate() {
        let result = Arc::new(Capture::default());
        let req = Request {
            id: i as u64 + 1,
            tokens: vec![2, 4],
            media: vec![],
            sampling: Default::default(),
            max_new_tokens: 1,
            priority: 0,
            tenant,
            extra: vec![],
            top_logprobs: None,
            output: result.clone(),
        };
        engine
            .try_accept(Command::Admit(Box::new(Admission::local(req))))
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut notices = vec![];
        while !notices.iter().any(|n| matches!(n, Notice::Retired(_))) {
            engine.poll(PollBudget::default(), &mut notices);
            assert!(Instant::now() < deadline, "{notices:?}");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(*result.0.lock(), [[1], [2], [3], [2]][i], "{notices:?}");
    }
}
