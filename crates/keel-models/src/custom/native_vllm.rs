//! Private request scheduling with one vLLM multiprocessing world per replica.
//! Only the coordinator inherits an engine socket. A worker joins that same
//! world and has no Keel request queue or independently advertised capacity.
use super::native;
use keel_engine_protocol::SpawnConfig;
use keel_router::MemberAssignment;
use keel_serving::{Deployment, ReplicaPlan};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{path::PathBuf, process::Command};

/// Node-local interpreter and optional source tree to put first on PYTHONPATH.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NativeRuntime {
    pub python_bin: PathBuf,
    /// Select the standalone SDK by pointing at its Python source directory.
    pub keel_python_dir: Option<PathBuf>,
    pub vllm_keel_dir: Option<PathBuf>,
}

impl Default for NativeRuntime {
    fn default() -> Self {
        Self {
            python_bin: "python".into(),
            keel_python_dir: None,
            vllm_keel_dir: None,
        }
    }
}

/// Model settings shared by every member. Concurrency, devices, rank topology
/// and the rendezvous endpoint come exclusively from the assigned plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NativeOptions {
    pub max_model_len: u32,
    pub dtype: String,
    pub kv_cache_dtype: String,
    #[serde(deserialize_with = "native::fraction")]
    pub gpu_memory_utilization: f64,
    pub trust_remote_code: bool,
    pub enforce_eager: bool,
    pub cp_kv_cache_interleave_size: u32,
}

impl Default for NativeOptions {
    fn default() -> Self {
        Self {
            max_model_len: 4096,
            dtype: "auto".into(),
            kv_cache_dtype: "auto".into(),
            gpu_memory_utilization: 0.9,
            trust_remote_code: false,
            enforce_eager: false,
            cp_kv_cache_interleave_size: 1,
        }
    }
}

fn engine_args(execution: &MemberAssignment, options: &NativeOptions) -> Result<Value, String> {
    let group = &execution.group;
    let p = &group.parallelism;
    if !group.collectives.is_empty()
        || p.axes
            .keys()
            .any(|axis| !matches!(axis.as_str(), "pcp" | "ep"))
    {
        return Err(
            "native vLLM manages its own collectives and supports TP, PP, DCP, PCP and EP".into(),
        );
    }
    let pcp = p.axes.get("pcp").copied().unwrap_or(1);
    let data_width = p.tp.checked_mul(pcp).ok_or("TP × PCP overflow")?;
    if data_width.checked_mul(p.pp) != Some(group.world_size() as u32) {
        return Err("native vLLM requires TP × PP × PCP ranks".into());
    }
    if p.axes.get("ep").is_some_and(|&width| width != data_width) {
        return Err("vLLM experts span the TP × PCP group".into());
    }
    if (pcp == 1 && !p.tp.is_multiple_of(p.dcp))
        || (pcp != 1 && ![1, pcp, data_width].contains(&p.dcp))
    {
        return Err("invalid DCP width for vLLM TP and PCP".into());
    }

    if options.max_model_len == 0 || options.cp_kv_cache_interleave_size == 0 {
        return Err("native context and interleave sizes must be positive".into());
    }
    let mut args = serde_json::to_value(options).map_err(|e| e.to_string())?;
    args["distributed_executor_backend"] = json!("mp");
    args["data_parallel_backend"] = json!("mp");
    args["tensor_parallel_size"] = json!(p.tp);
    args["pipeline_parallel_size"] = json!(p.pp);
    args["decode_context_parallel_size"] = json!(p.dcp);
    args["prefill_context_parallel_size"] = json!(pcp);
    args["enable_expert_parallel"] = json!(p.axes.contains_key("ep"));
    args["nnodes"] = json!(group.members.len());
    args["node_rank"] = json!(execution.member);

    if group.distributed() {
        let (host, port) = group
            .rendezvous
            .as_deref()
            .and_then(native::rendezvous)
            .ok_or("native vLLM requires a coordinator host:port for rendezvous")?;
        args["master_addr"] = json!(host);
        args["master_port"] = json!(port);
    }
    Ok(args)
}

pub struct NativeLaunch(native::Launch);

impl NativeLaunch {
    pub fn from_plan<D: Deployment>(
        plan: &ReplicaPlan<D>,
        runtime: &NativeRuntime,
        options: &NativeOptions,
    ) -> Result<Self, String> {
        native::validate(plan, &runtime.python_bin)?;
        if !(options.gpu_memory_utilization > 0.0 && options.gpu_memory_utilization <= 1.0) {
            return Err("gpu_memory_utilization must be in (0, 1]".into());
        }
        let mut args = engine_args(&plan.execution, options)?;
        args["max_num_batched_tokens"] = json!(plan.max_batch_tokens);
        if let Some(bytes) = plan.available_kv_bytes {
            args["kv_cache_memory_bytes"] = json!(bytes);
        }
        if runtime.keel_python_dir.is_some() && runtime.vllm_keel_dir.is_some() {
            return Err("choose either keel_python_dir or vllm_keel_dir".into());
        }
        let sdk = runtime.keel_python_dir.as_deref();
        if sdk.is_some() {
            args["skip_tokenizer_init"] = json!(true);
        }
        native::Launch::new(
            plan,
            &runtime.python_bin,
            sdk.or(runtime.vllm_keel_dir.as_deref()),
            sdk.map(|_| "vllm"),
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
