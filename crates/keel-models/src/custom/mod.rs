//! Composable adapters and the shared serving API.
pub use keel_node::launch as engine;
pub use keel_render::{output, tools};
pub use keel_serving::{billing, config, hooks, management, qos, serving, text};

pub mod generation {
    pub use keel_preprocess::generation::*;
    pub use keel_render::generation::Sampling;
}
pub mod tokenize {
    pub use keel_render::tokenize::*;
    pub use keel_tokenize::mock_tokenizer;
    /// The three-stage split used by the bundled model: digits, CJK runs, then the rest.
    pub const DEEPSEEK_SPLITS: [&str; 3] = [
        "\\p{N}{1,3}",
        "[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+",
        "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
    ];
    /// The single split of Llama 3.
    pub const LLAMA3_SPLIT: &str = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    /// The single split of Qwen 2.
    pub const QWEN2_SPLIT: &str = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
}
pub mod sharding {
    pub use keel_engine::transfer::ContiguousShards;
}
pub mod checkpoint;
pub mod native_sglang;
pub mod native_vllm;
pub use keel_constraints::policy as schema;
pub mod vllm;

mod native {
    use keel_engine_protocol::{ENGINE_FD_ENV, SpawnConfig};
    use keel_router::ReplicaRole;
    use keel_serving::{Deployment, ReplicaPlan};
    use serde_json::{Value, json};
    use std::{net::SocketAddr, path::Path, process::Command};

    // Flattened assignment fields may carry serde_json's arbitrary-precision number representation.
    pub(super) fn fraction<'de, D: serde::Deserializer<'de>>(input: D) -> Result<f64, D::Error> {
        use serde::Deserialize;
        serde_json::Number::deserialize(input)?
            .as_f64()
            .ok_or_else(|| serde::de::Error::custom("invalid memory fraction"))
    }

    pub(super) fn rendezvous(address: &str) -> Option<(String, u16)> {
        if let Ok(addr) = address.parse::<SocketAddr>() {
            let ip = addr.ip().to_canonical();
            return (addr.port() != 0
                && !ip.is_unspecified()
                && !ip.is_loopback()
                && !ip.is_multicast())
            .then(|| (ip.to_string(), addr.port()));
        }
        // Resolve a node name on the workers, outside the scheduling loop.
        let (host, port) = address.rsplit_once(':')?;
        let port: u16 = port.parse().ok()?;
        let name = host.strip_suffix('.').unwrap_or(host);
        (port != 0
            && !name.eq_ignore_ascii_case("localhost")
            && name.len() <= 253
            && name.bytes().any(|b| b.is_ascii_alphabetic())
            && name.split('.').all(|s| {
                (1..=63).contains(&s.len())
                    && !s.starts_with('-')
                    && !s.ends_with('-')
                    && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
            }))
        .then(|| (host.to_owned(), port))
    }

    pub(super) fn validate<D: Deployment>(
        plan: &ReplicaPlan<D>,
        python: &Path,
    ) -> Result<(), String> {
        plan.execution.validate()?;
        if plan.role != ReplicaRole::Hybrid
            || plan
                .tier
                .as_ref()
                .is_none_or(|tier| tier.as_str().trim().is_empty())
            || plan.dry_run
            || plan.mock
        {
            return Err("native generation needs a real Hybrid replica with a tier".into());
        }
        if plan.enable_vision
            || plan.reusable_frontier
            || plan.max_configured_spec_width() != 0
            || plan
                .speculation
                .is_some_and(|s| s.chain_max_members > 0 || s.suffix_max_tokens > 0)
            || plan.kv_backing.is_some()
        {
            return Err(
                "native generation requires private text without external KV or speculation".into(),
            );
        }
        if plan.devices != plan.execution.local_plan()?.devices
            || plan.max_seqs == 0
            || plan.max_batch_tokens < plan.max_seqs
            || plan.startup_timeout.is_zero()
            || std::time::Instant::now()
                .checked_add(plan.startup_timeout)
                .is_none()
            || plan.available_kv_bytes == Some(0)
            || python.as_os_str().is_empty()
        {
            return Err("invalid native devices, capacity, startup timeout or interpreter".into());
        }

        let group = &plan.execution.group;
        let width = group.members[0].ranks.len();
        for (index, member) in group.members.iter().enumerate() {
            let first = index * width;
            if member.devices.len() != width
                || member.ranks.len() != width
                || !member
                    .ranks
                    .iter()
                    .copied()
                    .eq(first as u32..(first + width) as u32)
            {
                return Err("expected contiguous equal-width ranks with one GPU per rank".into());
            }
        }

        Ok(())
    }

    pub(super) struct Launch {
        config: SpawnConfig,
        coordinator: bool,
    }

    impl Launch {
        pub(super) fn new<D: Deployment>(
            plan: &ReplicaPlan<D>,
            python: &Path,
            root: Option<&Path>,
            adapter: Option<&str>,
            args: Value,
        ) -> Result<Self, String> {
            let mut config = SpawnConfig::new(python);
            config.client.startup_timeout = plan.startup_timeout;
            config.client.prepare_timeout = plan.startup_timeout;
            let entry = if let Some(adapter) = adapter {
                if plan.idle_gpu_utilization.is_some() {
                    return Err("standalone SDK does not manage idle GPU utilization".into());
                }
                ["keel_engine", "--adapter", adapter]
            } else {
                ["vllm.keel", "--model-impl", "native_vllm"]
            };
            config.args.push("-m".into());
            config.args.extend(entry.map(String::from));
            config.args.extend([
                "--model-path".into(),
                plan.checkpoint
                    .to_str()
                    .ok_or("native checkpoint path must be UTF-8")?
                    .to_owned(),
                "--model-id".into(),
                plan.model_id.clone(),
                "--max-seqs".into(),
                plan.max_seqs.to_string(),
                "--config-json".into(),
                json!({"cache_scope":"keel","native_args":args}).to_string(),
            ]);
            if let Some(util) = plan.idle_gpu_utilization {
                config
                    .args
                    .extend(["--idle-gpu-utilization".into(), util.to_string()]);
            }
            if let Some(root) = root {
                if root.as_os_str().is_empty() {
                    return Err("empty native Python source directory".into());
                }
                let inherited = std::env::var_os("PYTHONPATH").unwrap_or_default();
                let path = std::env::join_paths(std::iter::once(root.to_owned()).chain(
                    std::env::split_paths(&inherited).filter(|p| !p.as_os_str().is_empty()),
                ))
                .map_err(|e| e.to_string())?;
                config.env.push((
                    "PYTHONPATH".into(),
                    path.into_string()
                        .map_err(|_| "native PYTHONPATH must be UTF-8")?,
                ));
            }
            keel_serving::process::apply_placement(
                &mut config,
                plan.cpu_affinity.as_deref(),
                &plan.rank_cpusets,
                Some(&plan.devices.join(",")),
            );
            Ok(Self {
                config,
                coordinator: plan.execution.is_coordinator(),
            })
        }

        pub(super) fn request_spawn(self) -> Result<SpawnConfig, String> {
            if !self.coordinator {
                return Err("a headless native member cannot register a request endpoint".into());
            }
            Ok(self.config)
        }

        pub(super) fn member_command(self) -> Result<Command, String> {
            if self.coordinator {
                return Err("member zero must own the native engine socket".into());
            }
            let mut command = Command::new(self.config.program);
            command
                .args(self.config.args)
                .envs(self.config.env)
                .env_remove(ENGINE_FD_ENV);
            Ok(command)
        }
    }
}
