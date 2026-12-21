//! Native request scheduling for a local ByteLevel checkpoint.
#[path = "native_vllm/text.rs"]
mod text;

use keel_models::custom::native_sglang::{SglangLaunch, SglangOptions, SglangRuntime};
use keel_serving::{
    BackendOptions, Deployment, Profile, ReplicaPlan, config::Empty, text::TextModel,
};
use std::{path::Path, process::Command};

#[derive(Default, Debug, Clone)]
struct NativeText;
type TextOptions = text::TextOptions<SglangOptions>;

impl Profile for NativeText {
    const MODEL_ID: &'static str = "native-text";
    type Hardware = SglangRuntime;
    type ModelOptions = TextOptions;
    type ReplicaOptions = Empty;
}

fn launch(plan: &ReplicaPlan<NativeText>) -> Result<SglangLaunch, String> {
    // The serving CLI supplies step scheduler defaults to replica hosts. Only
    // explicit environment overrides are requests for these optimizations.
    let mut native = plan.clone();
    if std::env::var_os("KEEL_SUFFIX_DRAFT_MAX_TOKENS").is_none()
        && std::env::var_os("KEEL_SPEC_DEPTH2_DRAFT").is_none()
    {
        native.speculation = None;
    }
    SglangLaunch::from_plan(&native, &plan.backend.hardware, &plan.backend.model.native)
}

impl Deployment for NativeText {
    type Model = TextModel<Self>;
    const COMMAND: &'static str = "native_sglang";
    const BACKEND: &'static str = "native_sglang";

    fn extra_usage() -> &'static str {
        "    --model-option KEY=VALUE (repeatable)\n        python_bin, keel_python_dir, terminal_tokens (CSV or JSON array), dtype, kv_cache_dtype, context_length, mem_fraction_static, chunked_prefill_size, disable_cuda_graph, trust_remote_code"
    }

    fn parse_option(
        cfg: &mut BackendOptions<Self>,
        flag: &str,
        args: &mut std::vec::IntoIter<String>,
    ) -> Result<(), String> {
        let (key, value) = text::option(flag, args)?;
        let native = &mut cfg.model.native;
        match key.as_str() {
            "python_bin" => cfg.hardware.python_bin = value.into(),
            "keel_python_dir" => cfg.hardware.keel_python_dir = Some(value.into()),
            "terminal_tokens" => cfg.model.terminal_tokens = text::terminals(&value)?,
            "dtype" => native.dtype = value,
            "kv_cache_dtype" => native.kv_cache_dtype = value,
            "context_length" => native.context_length = text::parse(&key, &value)?,
            "mem_fraction_static" => native.mem_fraction_static = text::parse(&key, &value)?,
            "chunked_prefill_size" => native.chunked_prefill_size = text::parse(&key, &value)?,
            "disable_cuda_graph" => native.disable_cuda_graph = text::parse(&key, &value)?,
            "trust_remote_code" => native.trust_remote_code = text::parse(&key, &value)?,
            _ => return Err(format!("unknown model option {key}")),
        }
        Ok(())
    }

    fn load(dir: &Path, id: &str, cfg: &TextOptions) -> Result<Self::Model, String> {
        text::load(
            dir,
            id,
            cfg.native.context_length.saturating_sub(1),
            &cfg.terminal_tokens,
        )
    }

    fn initial_domain(_: &Self::Model, _: u32) -> keel_engine::Domain {
        keel_engine::Domain {
            cache_compat: 0,
            page_tokens: 0,
            kinds: Vec::new(),
        }
    }

    fn validate_plan(plan: &ReplicaPlan<Self>) -> Result<(), String> {
        launch(plan).map(drop)
    }

    fn request_spawn(
        plan: &ReplicaPlan<Self>,
    ) -> Result<Option<keel_engine_protocol::SpawnConfig>, String> {
        launch(plan)?.request_spawn().map(Some)
    }

    fn member_command(plan: &ReplicaPlan<Self>) -> Result<Command, String> {
        launch(plan)?.member_command()
    }
}

fn main() {
    text::run::<NativeText>()
}

#[cfg(test)]
#[path = "native_vllm/fixture.rs"]
mod fixture;

#[cfg(test)]
mod tests {
    use super::*;
    use fixture::fixture;
    use serde_json::Value;

    #[test]
    fn cli_and_members_use_one_native_world() {
        let mut p = fixture(0);
        for arg in [
            "python_bin=/opt/python",
            "keel_python_dir=/opt/sdk",
            "context_length=2048",
            "mem_fraction_static=0.5",
            "disable_cuda_graph=true",
            "trust_remote_code=true",
            "terminal_tokens=<|im_end|>,<|endoftext|>",
        ] {
            NativeText::parse_option(
                &mut p.backend,
                "--model-option",
                &mut vec![arg.to_string()].into_iter(),
            )
            .unwrap();
        }
        p.execution.group.parallelism.axes.insert("ep".into(), 2);
        let cfg = NativeText::request_spawn(&p).unwrap().unwrap();
        assert_eq!(cfg.args[..4], ["-m", "keel_engine", "--adapter", "sglang"]);
        assert_eq!(cfg.program, Path::new("/opt/python"));
        assert!(
            cfg.env
                .iter()
                .any(|(k, v)| k == "PYTHONPATH" && v.starts_with("/opt/sdk"))
        );
        assert_eq!(cfg.client.prepare_timeout, p.startup_timeout);
        assert_eq!(cfg.client.startup_timeout, p.startup_timeout);
        assert_eq!(
            p.backend.model.terminal_tokens,
            ["<|im_end|>", "<|endoftext|>"]
        );
        let mut conf: Value = serde_json::from_str(cfg.args.last().unwrap()).unwrap();
        let args = &mut conf["native_args"];
        for key in ["tp_size", "pp_size", "ep_size", "nnodes"] {
            assert_eq!(args[key], 2);
        }
        assert_eq!(args["node_rank"], 0);
        assert_eq!(args["dist_init_addr"], "192.0.2.1:29500");
        assert_eq!(args["context_length"], 2048);
        assert_eq!(args["mem_fraction_static"], 0.5);
        assert_eq!(args["disable_cuda_graph"], true);
        assert_eq!(args["trust_remote_code"], true);
        assert!(NativeText::member_command(&p).is_err());
        p.execution.member = 1;
        p.devices = p.execution.local_plan().unwrap().devices.clone();
        assert!(NativeText::request_spawn(&p).is_err());
        let worker = NativeText::member_command(&p).unwrap();
        assert!(
            worker
                .get_envs()
                .any(|(k, v)| k == keel_engine_protocol::ENGINE_FD_ENV && v.is_none())
        );
        assert!(
            worker
                .get_envs()
                .any(|(k, v)| k == "CUDA_VISIBLE_DEVICES" && v == Some("2,3".as_ref()))
        );
        args["node_rank"] = 1.into();
        assert_eq!(
            serde_json::from_str::<Value>(worker.get_args().last().unwrap().to_str().unwrap())
                .unwrap(),
            conf
        );
    }

    #[test]
    fn rejects_incompatible_plans() {
        let invalid: &[fn(&mut ReplicaPlan<NativeText>)] = &[
            |p| p.available_kv_bytes = Some(1),
            |p| p.execution.group.parallelism.dcp = 2,
            |p| {
                p.execution.group.parallelism.axes.insert("pcp".into(), 2);
            },
            |p| p.execution.group.rendezvous = Some("localhost:29500".into()),
            |p| p.execution.group.members[0].ranks.swap(0, 1),
            |p| p.devices.clear(),
            |p| p.enable_vision = true,
            |p| p.spec_width = 1,
            |p| p.backend.model.native.mem_fraction_static = f64::NAN,
        ];
        for change in invalid {
            let mut p = fixture(0);
            change(&mut p);
            assert!(NativeText::validate_plan(&p).is_err());
        }
    }
}
