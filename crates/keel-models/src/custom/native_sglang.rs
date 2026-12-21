//! Private SGLang request scheduling with one engine endpoint per world.
use super::native;
use keel_engine_protocol::SpawnConfig;
use keel_serving::{Deployment, ReplicaPlan};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{path::PathBuf, process::Command};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SglangRuntime {
    pub python_bin: PathBuf,
    /// Omit for an installed keel-engine package.
    pub keel_python_dir: Option<PathBuf>,
}

impl Default for SglangRuntime {
    fn default() -> Self {
        Self {
            python_bin: "python".into(),
            keel_python_dir: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SglangOptions {
    pub context_length: u32,
    pub dtype: String,
    pub kv_cache_dtype: String,
    #[serde(deserialize_with = "native::fraction")]
    pub mem_fraction_static: f64,
    pub chunked_prefill_size: i32,
    pub disable_cuda_graph: bool,
    pub trust_remote_code: bool,
}

impl Default for SglangOptions {
    fn default() -> Self {
        Self {
            context_length: 4096,
            dtype: "auto".into(),
            kv_cache_dtype: "auto".into(),
            mem_fraction_static: 0.7,
            chunked_prefill_size: 2048,
            disable_cuda_graph: false,
            trust_remote_code: false,
        }
    }
}

pub struct SglangLaunch(native::Launch);

impl SglangLaunch {
    pub fn from_plan<D: Deployment>(
        plan: &ReplicaPlan<D>,
        runtime: &SglangRuntime,
        options: &SglangOptions,
    ) -> Result<Self, String> {
        native::validate(plan, &runtime.python_bin)?;
        if plan.available_kv_bytes.is_some()
            || plan.prefill_available_kv_bytes.is_some()
            || plan.decode_available_kv_bytes.is_some()
        {
            return Err("SGLang cannot enforce a KV byte limit with mem_fraction_static".into());
        }
        if options.context_length < 2
            || !(options.mem_fraction_static > 0.0 && options.mem_fraction_static <= 1.0)
            || (options.chunked_prefill_size <= 0 && options.chunked_prefill_size != -1)
        {
            return Err(
                "invalid SGLang context length, memory fraction or prefill chunk size".into(),
            );
        }
        let group = &plan.execution.group;
        let p = &group.parallelism;
        let ep = p.axes.get("ep").copied().unwrap_or(1);
        let nodes = group.members.len() as u32;
        if !group.collectives.is_empty()
            || p.dcp != 1
            || p.axes.keys().any(|axis| axis != "ep")
            || p.tp.checked_mul(p.pp) != Some(group.world_size() as u32)
            || !p.tp.is_multiple_of(ep)
            || !nodes.max(p.pp).is_multiple_of(nodes.min(p.pp))
            || !p.tp.is_multiple_of((nodes / p.pp).max(1))
        {
            return Err("invalid SGLang TP, PP, EP or node topology".into());
        }
        let mut args = serde_json::to_value(options).map_err(|e| e.to_string())?;
        args["tp_size"] = json!(p.tp);
        args["pp_size"] = json!(p.pp);
        args["ep_size"] = json!(ep);
        args["nnodes"] = json!(nodes);
        args["node_rank"] = json!(plan.execution.member);
        if group.distributed() {
            let address = group
                .rendezvous
                .as_deref()
                .filter(|s| native::rendezvous(s).is_some())
                .ok_or("SGLang requires a reachable rendezvous host:port")?;
            args["dist_init_addr"] = json!(address);
        }
        native::Launch::new(
            plan,
            &runtime.python_bin,
            runtime.keel_python_dir.as_deref(),
            Some("sglang"),
            args,
        )
        .map(Self)
    }

    pub fn request_spawn(self) -> Result<SpawnConfig, String> {
        self.0.request_spawn()
    }

    pub fn member_command(self) -> Result<Command, String> {
        self.0.member_command()
    }
}
