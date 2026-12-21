//! Native request scheduling for a local ByteLevel checkpoint.
#[path = "native_vllm/text.rs"]
mod text;

use keel_models::custom::native_vllm::{NativeLaunch, NativeOptions, NativeRuntime};
use keel_serving::{
    BackendOptions, Deployment, Profile, ReplicaPlan, config::Empty, text::TextModel,
};
use std::{path::Path, process::Command};

#[derive(Default, Debug, Clone)]
struct NativeText;
type TextOptions = text::TextOptions<NativeOptions>;

impl Profile for NativeText {
    const MODEL_ID: &'static str = "native-text";
    type Hardware = NativeRuntime;
    type ModelOptions = TextOptions;
    type ReplicaOptions = Empty;
}

fn launch(plan: &ReplicaPlan<NativeText>) -> Result<NativeLaunch, String> {
    NativeLaunch::from_plan(plan, &plan.backend.hardware, &plan.backend.model.native)
}

impl Deployment for NativeText {
    type Model = TextModel<Self>;
    const COMMAND: &'static str = "native_vllm";
    const BACKEND: &'static str = "native_vllm";

    fn extra_usage() -> &'static str {
        "    --model-option KEY=VALUE (repeatable)\n        python_bin, keel_python_dir, vllm_keel_dir, terminal_tokens (CSV or JSON array), dtype, kv_cache_dtype, max_model_len, gpu_memory_utilization, cp_kv_cache_interleave_size, enforce_eager, trust_remote_code"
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
            "vllm_keel_dir" => cfg.hardware.vllm_keel_dir = Some(value.into()),
            "terminal_tokens" => cfg.model.terminal_tokens = text::terminals(&value)?,
            "dtype" => native.dtype = value,
            "kv_cache_dtype" => native.kv_cache_dtype = value,
            "max_model_len" => native.max_model_len = text::parse(&key, &value)?,
            "gpu_memory_utilization" => native.gpu_memory_utilization = text::parse(&key, &value)?,
            "cp_kv_cache_interleave_size" => {
                native.cp_kv_cache_interleave_size = text::parse(&key, &value)?
            }
            "enforce_eager" => native.enforce_eager = text::parse(&key, &value)?,
            "trust_remote_code" => native.trust_remote_code = text::parse(&key, &value)?,
            _ => return Err(format!("unknown model option {key}")),
        }
        Ok(())
    }

    fn load(dir: &Path, id: &str, cfg: &TextOptions) -> Result<Self::Model, String> {
        text::load(dir, id, cfg.native.max_model_len, &cfg.terminal_tokens)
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
#[path = "native_vllm/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "native_vllm/fixture.rs"]
mod fixture;
