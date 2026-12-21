use super::super::{Deployment, Policy, deployment, replay, serving_codec, wire};
use super::{
    Binding, MasterV2,
    host::{BLOCK, OWNERS},
    tree::{Hash, hash},
};
use keel_migrate::{Protocol, host::HostProfile};
use keel_serving::{Deployment as _, Profile, config::MasterConfig};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    io::{self, Read},
    thread,
};

fn canonical(value: impl Serialize) -> Result<Vec<u8>, String> {
    // Flattened config fields require a self-describing intermediate.
    let mut data = serde_json::to_value(value).map_err(|e| e.to_string())?;
    data.sort_all_objects();
    serde_json::to_vec(&data).map_err(|e| e.to_string())
}

fn checkpoint(cfg: &MasterConfig<Deployment>) -> Result<(Hash, Hash), String> {
    let model = &cfg.model;
    let mut weights = BTreeMap::<String, Hash>::new();
    let mut tokenizer = BTreeMap::<String, Hash>::new();
    if let Some(root) = &model.model_path {
        let mut read = || -> io::Result<()> {
            let mut assets = Vec::new();
            for entry in fs::read_dir(root)? {
                let entry = entry?;
                let Ok(name) = entry.file_name().into_string() else {
                    continue;
                };
                let weight = match name.as_str() {
                    "config.json" | "model.safetensors.index.json" => true,
                    n if n.ends_with(".safetensors") && !model.mock => true,
                    "tokenizer.json"
                    | "tokenizer_config.json"
                    | "special_tokens_map.json"
                    | "generation_config.json"
                    | "chat_template.jinja"
                    | "preprocessor_config.json"
                    | "added_tokens.json"
                    | "tokenizer.model" => false,
                    _ => continue,
                };
                let metadata = fs::metadata(entry.path())?;
                if !metadata.is_file() || metadata.len() == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "invalid checkpoint asset",
                    ));
                }
                assets.push((name, weight, metadata.len(), metadata.modified()?));
            }
            // Shards are independent. Bound both parallel reads and scratch
            // memory, then construct the same canonical manifest in name order.
            assets.sort_unstable_by_key(|v| std::cmp::Reverse(v.2));
            let cursor = std::sync::atomic::AtomicUsize::new(0);
            thread::scope(|scope| {
                let mut handles = Vec::new();
                for _ in 0..assets.len().min(6) {
                    handles.push(
                        thread::Builder::new()
                            .name("keel-model-hash".into())
                            .spawn_scoped(scope, || -> io::Result<Vec<(usize, Hash)>> {
                                let mut buf = vec![0u8; 2 << 20];
                                let mut results = Vec::new();
                                loop {
                                    let i =
                                        cursor.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    let Some((name, _, len, modified)) = assets.get(i) else {
                                        break;
                                    };
                                    let mut file = fs::File::open(root.join(name))?;
                                    let mut digest = Sha256::new();
                                    let mut bytes = 0u64;
                                    loop {
                                        let n = file.read(&mut buf)?;
                                        if n == 0 {
                                            break;
                                        }
                                        digest.update(&buf[..n]);
                                        bytes += n as u64;
                                    }
                                    if bytes != *len || file.metadata()?.modified()? != *modified {
                                        return Err(io::Error::new(
                                            io::ErrorKind::InvalidData,
                                            "checkpoint changed during fingerprinting",
                                        ));
                                    }
                                    results.push((i, digest.finalize().into()));
                                }
                                Ok(results)
                            })?,
                    );
                }
                for handle in handles {
                    for (i, digest) in handle
                        .join()
                        .map_err(|_| io::Error::other("checkpoint reader stopped"))??
                    {
                        let (name, weight, ..) = &assets[i];
                        let manifest = if *weight {
                            &mut weights
                        } else {
                            &mut tokenizer
                        };
                        manifest.insert(name.clone(), digest);
                    }
                }
                Ok(())
            })
        };
        read().map_err(|e| format!("migration checkpoint identity: {e}"))?;
        if !weights.contains_key("config.json")
            || !tokenizer.contains_key("tokenizer.json")
            || (!model.mock && !weights.keys().any(|n| n.ends_with(".safetensors")))
        {
            return Err(
                "migration needs checkpoint configuration, tokenizer and weight identities".into(),
            );
        }
    } else if model.mock {
        let (config, tokens) = deployment::mock_checkpoint();
        weights.insert("config.json".into(), Sha256::digest(config).into());
        tokenizer.insert("tokenizer.json".into(), Sha256::digest(tokens).into());
    } else {
        return Err("migration requires model_path for a real checkpoint".into());
    }
    Ok((
        hash((
            model.mock,
            model.dry_run,
            canonical(&model.backend)?,
            weights,
        )),
        hash((tokenizer, canonical(Policy::default())?)),
    ))
}

/// Bind the selected deployment before starting capture. Reading real
/// checkpoint assets can be expensive and belongs outside the router loop.
pub fn profile(cfg: &MasterConfig<Deployment>) -> Result<Box<dyn HostProfile>, String> {
    let (checkpoint, tokenizer) = checkpoint(cfg)?;
    let model = &cfg.model;
    let page = model.page_tokens;
    let mut router = cfg.router.clone();
    router.qos.billing.snapshot = Default::default();
    let binding = Binding {
        model_id: model.model_id.clone(),
        checkpoint,
        tokenizer,
        cache_layout: hash((
            page,
            serving_codec::deepseek_v41_cache_domain(0, page).kinds,
            serving_codec::deepseek_v41_full_cache_domain(0, page).kinds,
            deployment::DEEPSEEK_V41_FLASH_FRONTIER_GROUP_BYTES_PER_RANK,
            replay::DEEPSEEK_V41_DEFAULT_FULL_C2_MASK,
            canonical((&router.qos.physical, &cfg.roles))?,
            "contiguous-shards/v1;model-packings/v1;capability-plan/v1",
        )),
        frontier_restore: wire::DEEPSEEK_V41_FRONTIER_RESTORE_DIGEST.into(),
        job_codec: hash((
            serving_codec::reasoning_digest(),
            cfg.requires_compiled_constraints(),
            canonical((&cfg.gateway.admission, &cfg.gateway.chunk_cache))?,
            "job/v1;sampling/v1;grammar/v1;tools/v1;output-init/v1;media/v1;vision/v1;sse/v1",
        )),
        billing: hash((
            Deployment::NAMESPACE,
            canonical(&router.qos.billing)?,
            "history-keys/v1;usage-continuation/v1",
        )),
        worker_control: hash((
            Deployment::BACKEND,
            keel_engine_protocol::PROTOCOL_VERSION,
            cfg.cluster.enable_rdma,
            cfg.cluster.link_session_timeout_secs.get(),
            "registration/v1;execution-groups/v1;gateway-blocks/v1;master-switch/v1;http-forward/v1;authority-ofd/v1",
        )),
        policies: hash((
            canonical((&router, &cfg.management, &cfg.hooks))?,
            "qos/v1;resource/v1;balance/v1;eviction/v1;usage/v1",
        )),
        row_schemas: hash((
            MasterV2::VERSION,
            MasterV2::sections(),
            OWNERS,
            BLOCK as u32,
            keel_pages::Directory::migration_copy_width(),
            "postcard1:owner-u8/index-be32;length-be64;revision-u64;optional-block;packet-v1;components-v2",
        )),
    };
    if !MasterV2::validate_binding(&binding) || page == 0 {
        return Err("invalid DeepSeek migration configuration".into());
    }
    Ok(Box::new(binding))
}
