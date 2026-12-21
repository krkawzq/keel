use super::fixture::fixture;
use super::*;
use keel_router::{MemberAssignment, ReplicaRole};
use serde_json::Value;
use std::time::Duration;

fn plan(member: u32) -> ReplicaPlan<NativeText> {
    let mut plan = fixture(member);
    plan.execution.group.parallelism.dcp = 2;
    plan.available_kv_bytes = Some(1 << 30);
    plan
}

#[test]
fn native_members_share_one_world_and_use_disjoint_local_devices() {
    let leader = NativeText::request_spawn(&plan(0)).unwrap().unwrap();
    assert_eq!(
        leader.args[..4],
        ["-m", "vllm.keel", "--model-impl", "native_vllm"]
    );
    let worker = NativeText::member_command(&plan(1)).unwrap();
    let args: Vec<String> = worker
        .get_args()
        .map(|s| s.to_str().unwrap().to_owned())
        .collect();
    assert_eq!(worker.get_program(), leader.program);
    assert!(
        worker
            .get_envs()
            .any(|(k, v)| k == "CUDA_VISIBLE_DEVICES" && v == Some("2,3".as_ref()))
    );
    assert!(
        leader
            .env
            .contains(&("CUDA_VISIBLE_DEVICES".into(), "0,1".into()))
    );
    assert_eq!(leader.client.startup_timeout, Duration::from_secs(120));
    assert_eq!(leader.client.prepare_timeout, leader.client.startup_timeout);
    let (config, flags) = args.split_last().unwrap();
    assert_eq!(flags, &leader.args[..flags.len()]);
    let mut expected: Value = serde_json::from_str(leader.args.last().unwrap()).unwrap();
    let native = &mut expected["native_args"];
    assert_eq!(native["nnodes"], 2);
    assert_eq!(native["node_rank"], 0);
    assert_eq!(native["tensor_parallel_size"], 2);
    assert_eq!(native["pipeline_parallel_size"], 2);
    assert_eq!(native["decode_context_parallel_size"], 2);
    assert_eq!(native["master_addr"], "192.0.2.1");
    assert_eq!(native["master_port"], 29500);
    assert_eq!(native["max_num_batched_tokens"], 1024);
    native["node_rank"] = 1.into();
    assert_eq!(serde_json::from_str::<Value>(config).unwrap(), expected);
    assert!(NativeText::request_spawn(&plan(1)).is_err());
    assert!(NativeText::member_command(&plan(0)).is_err());
}

#[test]
fn native_group_rejects_misplaced_ranks_and_unsupported_contracts() {
    let invalid: &[fn(&mut ReplicaPlan<NativeText>)] = &[
        |p| p.execution.group.members[1].ranks.swap(0, 1),
        |p| p.execution.group.parallelism.dcp = 3,
        |p| p.execution.group.parallelism.tp = 1,
        |p| p.execution.group.rendezvous = None,
        |p| p.execution.group.rendezvous = Some("127.0.0.1:29500".into()),
        |p| p.execution.group.members[1].devices.clear(),
        |p| p.role = ReplicaRole::Decode,
        |p| p.spec_width = 1,
        |p| p.reusable_frontier = true,
        |p| p.startup_timeout = Duration::MAX,
        |p| p.enable_vision = true,
    ];
    for change in invalid {
        let mut p = plan(0);
        change(&mut p);
        assert!(NativeText::validate_plan(&p).is_err());
    }
}

#[test]
fn single_node_uses_the_member_world_without_a_remote_master() {
    let mut p = plan(0);
    p.execution = MemberAssignment::local(2, p.devices.clone());
    p.execution.group.parallelism.axes.insert("ep".into(), 2);
    let cfg = NativeText::request_spawn(&p).unwrap().unwrap();
    let config: Value = serde_json::from_str(cfg.args.last().unwrap()).unwrap();
    let native = &config["native_args"];
    assert_eq!(native["nnodes"], 1);
    assert_eq!(native["enable_expert_parallel"], true);
    assert!(native.get("master_addr").is_none());
}

#[test]
fn node_runtime_and_text_options_cross_only_their_owned_boundaries() {
    use keel_serving::config::{AssignedModelConfig, MasterConfig, NodeConfig};
    let cfg = MasterConfig::<NativeText>::from_toml_str(
        r#"
        [model]
        model_path = "/models/chat"
        terminal_tokens = ["<eos>"]
        [model.native]
        max_model_len = 32768
        cp_kv_cache_interleave_size = 8
        gpu_memory_utilization = 0.625
    "#,
    )
    .unwrap();
    let node = NodeConfig::<NativeText>::from_toml_str(
        r#"
        [hardware]
        python_bin = "/opt/runtime/bin/python"
        vllm_keel_dir = "/opt/python-engine"
    "#,
    )
    .unwrap();
    let assignment = AssignedModelConfig::<NativeText> {
        model_path: cfg.model.model_path,
        backend: cfg.model.backend,
        ..Default::default()
    };
    let wire = serde_json::to_string(&assignment).unwrap();
    assert!(!wire.contains("python_bin"));
    let mut p = plan(1);
    p.execution.group.rendezvous = Some("node-a:29601".into());
    p.backend.hardware = node.hardware.backend;
    p.backend.model = serde_json::from_str::<AssignedModelConfig<NativeText>>(&wire)
        .unwrap()
        .backend;
    let worker = NativeText::member_command(&p).unwrap();
    assert_eq!(worker.get_program(), Path::new("/opt/runtime/bin/python"));
    let args: Value =
        serde_json::from_str(worker.get_args().last().unwrap().to_str().unwrap()).unwrap();
    let native = &args["native_args"];
    assert_eq!(native["master_addr"], "node-a");
    assert_eq!(native["max_model_len"], 32768);
    assert_eq!(native["cp_kv_cache_interleave_size"], 8);
    assert_eq!(native["gpu_memory_utilization"], 0.625);
    assert_eq!(p.backend.model.terminal_tokens, ["<eos>"]);
}

#[test]
fn cli_selects_standalone_sdk_and_passes_native_options() {
    let mut p = plan(0);
    for arg in [
        "python_bin=/opt/python",
        "keel_python_dir=/opt/sdk",
        "max_model_len=512",
        "gpu_memory_utilization=0.5",
        "trust_remote_code=true",
        "enforce_eager=true",
        "terminal_tokens=<|im_end|>,<|endoftext|>",
    ] {
        NativeText::parse_option(
            &mut p.backend,
            "--model-option",
            &mut vec![arg.to_string()].into_iter(),
        )
        .unwrap();
    }
    let cfg = NativeText::request_spawn(&p).unwrap().unwrap();
    assert_eq!(cfg.args[..4], ["-m", "keel_engine", "--adapter", "vllm"]);
    let conf: Value = serde_json::from_str(cfg.args.last().unwrap()).unwrap();
    let args = &conf["native_args"];
    assert_eq!(args["max_model_len"], 512);
    assert_eq!(args["gpu_memory_utilization"], 0.5);
    assert_eq!(args["trust_remote_code"], true);
    assert_eq!(args["enforce_eager"], true);
    assert_eq!(
        p.backend.model.terminal_tokens,
        ["<|im_end|>", "<|endoftext|>"]
    );
    p.backend.hardware.vllm_keel_dir = Some("/opt/other".into());
    assert!(NativeText::validate_plan(&p).is_err());
}
