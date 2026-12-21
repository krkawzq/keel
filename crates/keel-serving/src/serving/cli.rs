use super::*;
pub(super) fn print_usage<D: Deployment>() {
    println!(
        "\
{command} — {model} control-plane & serving entrypoint

USAGE:
    {command} master [--config <master.toml>] [OPTIONS]
    {command} node [--config <node.toml>] [OPTIONS]
    {command} gateway [--config <gateway.toml>] [OPTIONS]
    {command} admin [--master-http <URL>] <SUBCOMMAND> [OPTIONS]
    {command} all-in-one [OPTIONS]

SUBCOMMANDS:
    master        Run Router + Admin HTTP server + optional embedded Gateway from master.toml
                  Overrides: --config, --link-listen, --link-advertise, --admin-bind,
                             --webui-bind <IP:PORT> (read-only), --gateway-bind, --no-gateway, --mock
    node          Run managed NodeAgent daemon driven by master assignments from node.toml
                  Overrides: --config, --master, --name, --role-hint, --link-listen,
                             --link-advertise, --transport-addr
    gateway       Run standalone stateless HTTP Gateway from gateway.toml
                  Overrides: --config, --master, --bind
    admin         Manage nodes, operations and cache migrations, watch cluster events (admin --help)
    all-in-one    Single-process local P+D+Router+Gateway cluster

ALL-IN-ONE FLAGS:
    --role <prefill|decode|both|hybrid>        hybrid runs both stages on each replica
    --hooks-config <hooks.toml>               Local lifecycle subscriptions
    --enable-rdma, --rdma-nics <LIST>        One RDMA Fabric per local NodeMaster
    --gpu-direct-rdma                        Require direct CUDA KV transfers
    --constraint-pool-config <pool.toml>      Local constraint compiler settings
    --media-url-text-fallback                 Render unavailable HTTP(S) images as text links
    --qos-config <qos.toml>                   Service groups (router or all-in-one)
    --replica-tiers <fast,slow,...>           One tier per Decode/Hybrid replica
    --spec-width <K>                         Fixed neural speculative width
    KEEL_SUFFIX_DRAFT_MAX_TOKENS             Host proposal limit (default 5, bounded by engine)
    --adaptive-spec-widths <64:4,256:3,...>  Inclusive batch limits and K, then regular Decode
    --idle-gpu-utilization <RATIO>            Expected idle GPU utilization ratio in (0, 1] (0 disables)
    --cost-config <cost.toml>                 Placement calibration (router or all-in-one)
    -h, --help                                Print this help message",command=D::COMMAND, model=D::MODEL_ID
    );
    let extra = D::extra_usage();
    if !extra.is_empty() {
        println!("\nMODEL-SPECIFIC STANDALONE FLAGS:\n{extra}");
    }
}

pub(super) fn next_arg(
    args: &mut impl Iterator<Item = String>,
    flag: &str,
) -> Result<String, String> {
    args.next()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_u16(val: &str, flag: &str) -> Result<u16, String> {
    val.parse::<u16>()
        .map_err(|e| format!("invalid value '{val}' for {flag}: {e}"))
}

fn parse_u32(val: &str, flag: &str) -> Result<u32, String> {
    val.parse::<u32>()
        .map_err(|e| format!("invalid value '{val}' for {flag}: {e}"))
}

fn parse_u64(val: &str, flag: &str) -> Result<u64, String> {
    val.parse::<u64>()
        .map_err(|e| format!("invalid value '{val}' for {flag}: {e}"))
}

fn parse_usize(val: &str, flag: &str) -> Result<usize, String> {
    val.parse::<usize>()
        .map_err(|e| format!("invalid value '{val}' for {flag}: {e}"))
}

fn parse_f64(val: &str, flag: &str) -> Result<f64, String> {
    let parsed = val
        .parse::<f64>()
        .map_err(|e| format!("invalid value '{val}' for {flag}: {e}"))?;
    if !parsed.is_finite() {
        return Err(format!("non-finite value '{val}' for {flag}"));
    }
    Ok(parsed)
}

fn parse_size_with_default_unit(val: &str, default_mult: u64, flag: &str) -> Result<u64, String> {
    let s = val.trim();
    if s.is_empty() {
        return Err(format!("empty size value for {flag}"));
    }
    let split_idx = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    let (num_str, suffix) = s.split_at(split_idx);
    if num_str.is_empty() {
        return Err(format!("invalid size '{val}' for {flag}"));
    }
    let num = num_str
        .parse::<u64>()
        .map_err(|e| format!("invalid size '{val}' for {flag}: {e}"))?;
    let mult = match suffix.to_ascii_lowercase().as_str() {
        "" => default_mult,
        "b" => 1,
        "k" | "kb" | "kib" => 1 << 10,
        "m" | "mb" | "mib" => 1 << 20,
        "g" | "gb" | "gib" => 1 << 30,
        "t" | "tb" | "tib" => 1 << 40,
        other => {
            return Err(format!(
                "unknown size suffix '{other}' in '{val}' for {flag} (expected B, K/KiB, M/MiB, G/GiB, or T/TiB)"
            ));
        }
    };
    num.checked_mul(mult)
        .ok_or_else(|| format!("size overflow '{val}' for {flag}"))
}

fn parse_byte_size_u64(val: &str, flag: &str) -> Result<u64, String> {
    parse_size_with_default_unit(val, 1, flag)
}

pub(super) fn parse_byte_size_usize(val: &str, flag: &str) -> Result<usize, String> {
    let bytes = parse_byte_size_u64(val, flag)?;
    usize::try_from(bytes).map_err(|_| format!("size '{val}' for {flag} exceeds usize range"))
}

pub(super) fn parse_storage_pool(val: &str, flag: &str) -> Result<StoragePoolSpec, String> {
    let (prio_str, rest) = val
        .split_once(':')
        .ok_or_else(|| format!("invalid {flag} '{val}' (expected <PRIORITY>:<DIR>:<SIZE>)"))?;
    let (dir_str, size_str) = rest
        .rsplit_once(':')
        .ok_or_else(|| format!("invalid {flag} '{val}' (expected <PRIORITY>:<DIR>:<SIZE>)"))?;
    let priority = parse_u16(prio_str, flag)?;
    if dir_str.is_empty() {
        return Err(format!("empty directory in {flag} '{val}'"));
    }
    // Bare integers default to MiB (`<PRIORITY>:<DIR>:<SIZE_MIB>`), while explicit suffixes override.
    let size_bytes = parse_size_with_default_unit(size_str, 1 << 20, flag)?;
    if size_bytes == 0 {
        return Err(format!(
            "storage pool size must be positive in {flag} '{val}'"
        ));
    }
    Ok(StoragePoolSpec {
        file_lifetime: Default::default(),
        priority,
        dir: PathBuf::from(dir_str),
        size_bytes,
    })
}

pub(super) fn parse_csv(val: &str) -> Vec<String> {
    val.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

pub(super) fn parse_all_in_one_subcmd<D: Deployment>(
    raw_args: Vec<String>,
) -> Result<Option<StandaloneConfig<D>>, String> {
    let mut cfg = StandaloneConfig::<D>::default();
    let mut args = raw_args.into_iter();

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage::<D>();
                return Ok(None);
            }
            "--bind" => {
                let val = next_arg(&mut args, "--bind")?;
                cfg.bind = val
                    .parse::<SocketAddr>()
                    .map_err(|e| format!("invalid --bind '{val}': {e}"))?;
            }
            "--proc-name" => cfg.proc_name = Some(next_arg(&mut args, "--proc-name")?),
            "--link-listen" => {
                let val = next_arg(&mut args, "--link-listen")?;
                let parsed = LinkAddr::from_str(&val)
                    .map_err(|e| format!("invalid --link-listen '{val}': {e}"))?;
                cfg.link_listen = Some(parsed);
            }
            "--link-advertise" => {
                let val = next_arg(&mut args, "--link-advertise")?;
                let _ = LinkAddr::from_str(&val)
                    .map_err(|e| format!("invalid --link-advertise '{val}': {e}"))?;
                cfg.link_advertise = Some(val);
            }
            "--router-peer" | "--router-addr" => {
                cfg.router_peer = next_arg(&mut args, arg.as_str())?;
            }
            "--router-ep" => cfg.router_ep = next_arg(&mut args, "--router-ep")?,
            "--transport-addr" => {
                cfg.transport_addr = Some(next_arg(&mut args, "--transport-addr")?);
            }
            "--enable-rdma" => cfg.enable_rdma = true,
            "--rdma-nics" => {
                let val = next_arg(&mut args, "--rdma-nics")?;
                cfg.rdma_nics = parse_csv(&val);
                cfg.enable_rdma = true;
            }
            "--gpu-direct-rdma" => cfg.gpu_direct_rdma = true,
            "--idle-gpu-utilization" => {
                let val = next_arg(&mut args, "--idle-gpu-utilization")?;
                let parsed = val
                    .parse::<f64>()
                    .map_err(|e| format!("invalid --idle-gpu-utilization '{val}': {e}"))?;
                crate::config::validate_idle_gpu_utilization(
                    "--idle-gpu-utilization",
                    Some(parsed),
                )?;
                cfg.idle_gpu_utilization = Some(parsed);
            }
            "--role" => {
                let val = next_arg(&mut args, "--role")?;
                cfg.role = match val.as_str() {
                    "hybrid" => NodeRole::Hybrid,
                    "prefill" | "p" => NodeRole::Prefill,
                    "decode" | "d" => NodeRole::Decode,
                    "both" | "pd" => NodeRole::Both,
                    other => {
                        return Err(format!(
                            "unknown --role '{other}' (expected prefill, decode, both, or hybrid)"
                        ));
                    }
                };
            }
            "--tier" => cfg.tier = next_arg(&mut args, "--tier")?,
            "--model-path" => {
                cfg.model_path = Some(PathBuf::from(next_arg(&mut args, "--model-path")?));
            }
            "--model-id" => {
                cfg.model_id = next_arg(&mut args, "--model-id")?;
                cfg.model_id_explicit = true;
            }
            "--dry-run" => cfg.dry_run = true,
            "--mock" => cfg.mock = true,
            "--tp" => {
                let val = next_arg(&mut args, "--tp")?;
                cfg.tp = parse_u32(&val, "--tp")?.max(1);
            }
            "--replicas" => {
                let val = next_arg(&mut args, "--replicas")?;
                cfg.replicas = parse_u32(&val, "--replicas")?.max(1);
            }
            "--cuda-devices" => {
                let val = next_arg(&mut args, "--cuda-devices")?;
                cfg.cuda_devices = parse_csv(&val);
            }
            "--page-tokens" => {
                let val = next_arg(&mut args, "--page-tokens")?;
                cfg.page_tokens = parse_u32(&val, "--page-tokens")?;
            }
            "--max-seqs" => {
                let val = next_arg(&mut args, "--max-seqs")?;
                cfg.max_seqs = parse_u32(&val, "--max-seqs")?;
            }
            "--max-batch-tokens" => {
                let val = next_arg(&mut args, "--max-batch-tokens")?;
                cfg.max_batch_tokens = parse_u32(&val, "--max-batch-tokens")?;
            }
            "--available-kv-bytes" => {
                let val = next_arg(&mut args, "--available-kv-bytes")?;
                cfg.available_kv_bytes = Some(parse_byte_size_u64(&val, "--available-kv-bytes")?);
            }
            "--kv-backing" => {
                let val = next_arg(&mut args, "--kv-backing")?;
                cfg.kv_backing = match val.as_str() {
                    "auto" => KvBackingMode::Auto,
                    "host" => KvBackingMode::Host,
                    "cuda" => KvBackingMode::Cuda,
                    other => {
                        return Err(format!(
                            "unknown --kv-backing '{other}' (expected auto, host, or cuda)"
                        ));
                    }
                };
            }
            "--no-draft" => cfg.no_draft = true,
            "--adaptive-spec-widths" => {
                let flag = "--adaptive-spec-widths";
                cfg.adaptive_spec_widths = next_arg(&mut args, flag)?
                    .split(',')
                    .map(|part| {
                        let (n, k) = part
                            .trim()
                            .split_once(':')
                            .ok_or_else(|| format!("{flag} expects max_batch:width pairs"))?;
                        Ok((parse_usize(n.trim(), flag)?, parse_u16(k.trim(), flag)?))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
            }
            "--spec-width" => {
                let val = next_arg(&mut args, "--spec-width")?;
                let parsed = parse_u32(&val, "--spec-width")?;
                cfg.spec_width = u16::try_from(parsed)
                    .map_err(|_| format!("--spec-width out of u16 range: {parsed}"))?;
            }
            "--prefill-coalesce-ms" => {
                let val = next_arg(&mut args, "--prefill-coalesce-ms")?;
                cfg.prefill_coalesce_ms = parse_u32(&val, "--prefill-coalesce-ms")?;
            }
            "--max-prefill-late-rows" => {
                let val = next_arg(&mut args, "--max-prefill-late-rows")?;
                cfg.max_prefill_late_rows = parse_u32(&val, "--max-prefill-late-rows")?;
            }
            "--prefill-chunk" => {
                let val = next_arg(&mut args, "--prefill-chunk")?;
                cfg.prefill_chunk = parse_u32(&val, "--prefill-chunk")?;
            }
            "--no-lookahead" => cfg.lookahead = false,
            "--startup-timeout-secs" => {
                let val = next_arg(&mut args, "--startup-timeout-secs")?;
                cfg.startup_timeout =
                    Duration::from_secs(parse_u64(&val, "--startup-timeout-secs")?);
            }
            "--handoff-slots" => {
                let val = next_arg(&mut args, "--handoff-slots")?;
                cfg.handoff_slots = parse_u32(&val, "--handoff-slots")?;
            }
            "--host-warm-slots" => {
                let val = next_arg(&mut args, "--host-warm-slots")?;
                cfg.host_warm_slots = parse_u32(&val, "--host-warm-slots")?;
            }
            "--host-warm-bytes" => {
                let val = next_arg(&mut args, "--host-warm-bytes")?;
                cfg.host_warm_bytes = Some(parse_byte_size_u64(&val, "--host-warm-bytes")?);
            }
            "--host-cold-slots" => {
                let val = next_arg(&mut args, "--host-cold-slots")?;
                cfg.host_cold_slots = parse_u32(&val, "--host-cold-slots")?;
            }
            "--host-cold-bytes" => {
                let val = next_arg(&mut args, "--host-cold-bytes")?;
                cfg.host_cold_bytes = Some(parse_byte_size_u64(&val, "--host-cold-bytes")?);
            }
            "--host-local-frontier-bytes" => {
                let val = next_arg(&mut args, "--host-local-frontier-bytes")?;
                cfg.host_local_frontier_bytes =
                    parse_byte_size_u64(&val, "--host-local-frontier-bytes")?;
            }
            "--host-pool-frontier-bytes" => {
                let val = next_arg(&mut args, "--host-pool-frontier-bytes")?;
                cfg.host_pool_frontier_bytes =
                    parse_byte_size_u64(&val, "--host-pool-frontier-bytes")?;
            }
            "--handoff-staging-slots" => {
                let val = next_arg(&mut args, "--handoff-staging-slots")?;
                cfg.handoff_staging_slots = parse_u32(&val, "--handoff-staging-slots")?;
            }
            "--storage-pool" => {
                let val = next_arg(&mut args, "--storage-pool")?;
                cfg.storage_pools
                    .push(parse_storage_pool(&val, "--storage-pool")?);
            }
            "--replica-tiers" => {
                let tiers = next_arg(&mut args, "--replica-tiers")?;
                cfg.replica_tiers = tiers.split(',').map(|t| t.trim().to_owned()).collect();
            }
            "--qos-config" => {
                let path = next_arg(&mut args, "--qos-config")?;
                let text = fs::read_to_string(&path)
                    .map_err(|e| format!("read --qos-config {path}: {e}"))?;
                cfg.qos =
                    toml::from_str(&text).map_err(|e| format!("parse --qos-config {path}: {e}"))?;
            }
            "--cost-config" => {
                let path = next_arg(&mut args, "--cost-config")?;
                let text = fs::read_to_string(&path)
                    .map_err(|e| format!("read --cost-config {path}: {e}"))?;
                cfg.cost = toml::from_str(&text)
                    .map_err(|e| format!("parse --cost-config {path}: {e}"))?;
            }
            "--min-gather-tokens" => {
                let val = next_arg(&mut args, "--min-gather-tokens")?;
                cfg.min_gather_tokens = parse_u32(&val, "--min-gather-tokens")?;
            }
            "--min-frontier-branch-tokens" => {
                let val = next_arg(&mut args, "--min-frontier-branch-tokens")?;
                cfg.min_frontier_branch_tokens = parse_u32(&val, "--min-frontier-branch-tokens")?;
            }
            "--handoff-select-lead-steps" => {
                let val = next_arg(&mut args, "--handoff-select-lead-steps")?;
                cfg.handoff_select_lead_steps = parse_u32(&val, "--handoff-select-lead-steps")?;
            }
            "--handoff-transfer-lead-steps" => {
                let val = next_arg(&mut args, "--handoff-transfer-lead-steps")?;
                cfg.handoff_transfer_lead_steps = parse_u32(&val, "--handoff-transfer-lead-steps")?;
            }
            "--prefill-cost-exponent" => {
                let val = next_arg(&mut args, "--prefill-cost-exponent")?;
                cfg.prefill.cost_exponent = parse_f64(&val, "--prefill-cost-exponent")?;
            }
            "--prefill-planning-horizon-steps" => {
                let val = next_arg(&mut args, "--prefill-planning-horizon-steps")?;
                cfg.prefill.planning_horizon_steps =
                    parse_u32(&val, "--prefill-planning-horizon-steps")?;
            }
            "--prefill-min-chunk-tokens" => {
                let val = next_arg(&mut args, "--prefill-min-chunk-tokens")?;
                cfg.prefill.min_chunk_tokens = parse_u32(&val, "--prefill-min-chunk-tokens")?;
            }
            "--max-outbound-pending-frames" => {
                let val = next_arg(&mut args, "--max-outbound-pending-frames")?;
                cfg.max_outbound_pending_frames =
                    parse_usize(&val, "--max-outbound-pending-frames")?;
            }
            "--max-outbound-pending-bytes" => {
                let val = next_arg(&mut args, "--max-outbound-pending-bytes")?;
                cfg.max_outbound_pending_bytes =
                    parse_byte_size_usize(&val, "--max-outbound-pending-bytes")?;
            }
            "--enable-vision" => cfg.enable_vision = true,
            "--no-vision" => cfg.enable_vision = false,
            "--media-url-text-fallback" => cfg.media_url_text_fallback = true,
            "--media-buffer-bytes" => {
                let val = next_arg(&mut args, "--media-buffer-bytes")?;
                cfg.media_buffer_bytes = parse_usize(&val, "--media-buffer-bytes")?;
            }
            "--media-fetch-timeout-ms" => {
                let val = next_arg(&mut args, "--media-fetch-timeout-ms")?;
                cfg.media_fetch_timeout_ms = parse_u64(&val, "--media-fetch-timeout-ms")?;
            }
            "--media-max-images" => {
                let val = next_arg(&mut args, "--media-max-images")?;
                cfg.media_max_images = Some(parse_usize(&val, "--media-max-images")?);
            }
            "--media-max-bytes" => {
                let val = next_arg(&mut args, "--media-max-bytes")?;
                cfg.media_max_bytes = Some(parse_usize(&val, "--media-max-bytes")?);
            }
            "--stash-bytes" => {
                let val = next_arg(&mut args, "--stash-bytes")?;
                cfg.stash_bytes = parse_byte_size_u64(&val, "--stash-bytes")?;
            }
            "--chunk-cache-bytes" => {
                let val = next_arg(&mut args, "--chunk-cache-bytes")?;
                cfg.chunk_cache_bytes = parse_byte_size_u64(&val, "--chunk-cache-bytes")?;
            }
            "--chunk-fetch-timeout-ms" => {
                let val = next_arg(&mut args, "--chunk-fetch-timeout-ms")?;
                cfg.chunk_fetch_timeout_ms = parse_u64(&val, "--chunk-fetch-timeout-ms")?;
            }
            "--with-preprocess" => cfg.with_preprocess = true,
            "--fixed-preprocess" => {
                cfg.with_preprocess = true;
                cfg.fixed_preprocess = true;
            }
            "--preprocess-ep" => cfg.preprocess_ep = next_arg(&mut args, "--preprocess-ep")?,
            "--gateway-id" => {
                let val = next_arg(&mut args, "--gateway-id")?;
                cfg.gateway_id = parse_u16(&val, "--gateway-id")?;
            }
            "--worker-threads" => {
                let val = next_arg(&mut args, "--worker-threads")?;
                cfg.worker_threads = parse_usize(&val, "--worker-threads")?.max(1);
            }
            "--constraint-pool-config" => {
                #[derive(serde::Deserialize)]
                #[serde(deny_unknown_fields)]
                struct File {
                    constraint_pool: keel_preprocess::PoolConfig,
                }
                let path = next_arg(&mut args, "--constraint-pool-config")?;
                let raw = fs::read_to_string(&path).map_err(|e| format!("read {path}: {e}"))?;
                cfg.constraint_pool = Some(
                    toml::from_str::<File>(&raw)
                        .map_err(|e| format!("parse {path}: {e}"))?
                        .constraint_pool,
                );
            }
            "--hooks-config" => {
                #[derive(serde::Deserialize)]
                #[serde(deny_unknown_fields)]
                struct File {
                    hooks: Vec<crate::hooks::HookConfig>,
                }
                let path = next_arg(&mut args, "--hooks-config")?;
                let raw = fs::read_to_string(&path).map_err(|e| format!("read {path}: {e}"))?;
                cfg.hooks = toml::from_str::<File>(&raw)
                    .map_err(|e| format!("parse {path}: {e}"))?
                    .hooks;
            }
            "--drain-timeout-secs" => {
                let val = next_arg(&mut args, "--drain-timeout-secs")?;
                cfg.drain_timeout = Duration::from_secs(parse_u64(&val, "--drain-timeout-secs")?);
            }
            other => D::parse_option(&mut cfg.backend, other, &mut args)?,
        }
    }

    cfg.validate()?;
    Ok(Some(cfg))
}

pub(super) fn parse_master_subcmd<D: Deployment>(
    raw_args: Vec<String>,
) -> Result<Option<MasterConfig<D>>, String> {
    let mut config_path: Option<PathBuf> = None;
    let mut link_listen: Option<String> = None;
    let mut link_advertise: Option<String> = None;
    let mut admin_bind: Option<String> = None;
    let mut webui_bind = None;
    let mut gateway_bind: Option<String> = None;
    let mut no_gateway = false;
    let mut mock = false;

    let mut it = raw_args.into_iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage::<D>();
                return Ok(None);
            }
            "--config" => config_path = Some(PathBuf::from(next_arg(&mut it, "--config")?)),
            "--link-listen" => link_listen = Some(next_arg(&mut it, "--link-listen")?),
            "--link-advertise" => link_advertise = Some(next_arg(&mut it, "--link-advertise")?),
            "--admin-bind" => admin_bind = Some(next_arg(&mut it, "--admin-bind")?),
            "--webui-bind" => {
                let addr = next_arg(&mut it, "--webui-bind")?;
                webui_bind = Some(
                    addr.parse()
                        .map_err(|e| format!("invalid --webui-bind '{addr}': {e}"))?,
                );
            }
            "--gateway-bind" => gateway_bind = Some(next_arg(&mut it, "--gateway-bind")?),
            "--no-gateway" => no_gateway = true,
            "--mock" => mock = true,
            other => return Err(format!("unknown option '{other}' for master subcommand")),
        }
    }

    let mut cfg = match config_path {
        // Validate the final topology after --no-gateway has been applied.
        Some(path) => {
            let raw = fs::read_to_string(&path)
                .map_err(|e| format!("read master config '{}': {e}", path.display()))?;
            toml::from_str(&raw).map_err(|e| format!("parse master.toml: {e}"))?
        }
        None => MasterConfig::default(),
    };
    if let Some(v) = link_listen {
        cfg.cluster.link_listen = v;
    }
    if let Some(v) = link_advertise {
        cfg.cluster.link_advertise = Some(v);
    }
    if let Some(v) = admin_bind {
        cfg.cluster.admin_bind = v;
    }
    if webui_bind.is_some() {
        cfg.cluster.webui_bind = webui_bind;
    }
    if let Some(v) = gateway_bind {
        cfg.gateway.bind = v;
    }
    if no_gateway {
        cfg.gateway.enabled = false;
    }
    if mock {
        cfg.model.mock = true;
    }
    cfg.validate()?;
    Ok(Some(cfg))
}

pub(super) fn parse_node_subcmd<D: Deployment>(
    raw_args: Vec<String>,
) -> Result<Option<NodeConfig<D>>, String> {
    let mut config_path: Option<PathBuf> = None;
    let mut master: Option<String> = None;
    let mut name: Option<String> = None;
    let mut role_hint: Option<String> = None;
    let mut link_listen: Option<String> = None;
    let mut link_advertise: Option<String> = None;
    let mut transport_addr: Option<String> = None;

    let mut it = raw_args.into_iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage::<D>();
                return Ok(None);
            }
            "--config" => config_path = Some(PathBuf::from(next_arg(&mut it, "--config")?)),
            "--master" => master = Some(next_arg(&mut it, "--master")?),
            "--name" => name = Some(next_arg(&mut it, "--name")?),
            "--role-hint" => role_hint = Some(next_arg(&mut it, "--role-hint")?),
            "--link-listen" => link_listen = Some(next_arg(&mut it, "--link-listen")?),
            "--link-advertise" => link_advertise = Some(next_arg(&mut it, "--link-advertise")?),
            "--transport-addr" => transport_addr = Some(next_arg(&mut it, "--transport-addr")?),
            other => return Err(format!("unknown option '{other}' for node subcommand")),
        }
    }

    let mut cfg = match config_path {
        Some(path) => NodeConfig::load(&path)?,
        None => NodeConfig::default(),
    };
    if let Some(v) = master {
        cfg.node.master = v;
    }
    if let Some(v) = name {
        cfg.node.name = v;
    }
    if let Some(v) = role_hint {
        cfg.node.role_hint = Some(v);
    }
    if let Some(v) = link_listen {
        cfg.node.link_listen = Some(v);
    }
    if let Some(v) = link_advertise {
        cfg.node.link_advertise = Some(v);
    }
    if let Some(v) = transport_addr {
        cfg.node.transport_addr = Some(v);
    }
    cfg.validate()?;
    Ok(Some(cfg))
}

pub(super) fn parse_gateway_subcmd<D: Deployment>(
    raw_args: Vec<String>,
) -> Result<Option<GatewayConfig<D>>, String> {
    let mut config_path: Option<PathBuf> = None;
    let mut master: Option<String> = None;
    let mut bind: Option<String> = None;

    let mut it = raw_args.into_iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage::<D>();
                return Ok(None);
            }
            "--config" => config_path = Some(PathBuf::from(next_arg(&mut it, "--config")?)),
            "--master" => master = Some(next_arg(&mut it, "--master")?),
            "--bind" => bind = Some(next_arg(&mut it, "--bind")?),
            other => return Err(format!("unknown option '{other}' for gateway subcommand")),
        }
    }

    let mut cfg = match config_path {
        Some(path) => GatewayConfig::load(&path)?,
        None => GatewayConfig::default(),
    };
    if let Some(v) = master {
        cfg.cluster.master = v;
    }
    if let Some(v) = bind {
        cfg.gateway.bind = v;
    }
    Ok(Some(cfg))
}

static PROCESS_STOP: std::sync::OnceLock<ServingShutdown> = std::sync::OnceLock::new();

extern "C" fn handle_shutdown_signal(sig: libc::c_int) {
    if let Some(stop) = PROCESS_STOP.get() {
        stop.request_signal(sig);
    }
}

fn install_signal_handlers() {
    // SAFETY: the stop handle is published before installing either handler.
    // The handler reads the initialized cell and only updates lock-free atomics.
    unsafe {
        libc::signal(
            libc::SIGINT,
            (handle_shutdown_signal as extern "C" fn(libc::c_int)) as libc::sighandler_t,
        );
        libc::signal(
            libc::SIGTERM,
            (handle_shutdown_signal as extern "C" fn(libc::c_int)) as libc::sighandler_t,
        );
    }
}

// ---------------------------------------------------------------------------
// Mode entrypoints
// ---------------------------------------------------------------------------

/// Process entry point. Installs termination handlers and reports CLI failures
/// with exit code 2 and runtime failures with exit code 1.
pub fn run<D: Deployment>() {
    run_with_args::<D>(env::args().skip(1).collect())
}

/// Process entry point for a launcher that has already consumed its own flags.
/// Pass only the serving arguments, without the executable name.
pub fn run_with_args<D: Deployment>(args: Vec<String>) {
    if let Err(err) = dispatch::<D>(args) {
        eprintln!("{err}");
        std::process::exit(match err {
            ServeError::Arguments(_) => 2,
            ServeError::Runtime(_) => 1,
        });
    }
}

/// Dispatch arguments without the executable name. The process entry point
/// owns signal handling and exit codes.
fn dispatch<D: Deployment>(mut args: Vec<String>) -> Result<(), ServeError> {
    use ServeError::{Arguments, Runtime};
    let first = args.first().map(String::as_str);
    match first {
        Some("-h" | "--help") => {
            print_usage::<D>();
            Ok(())
        }
        Some("admin") => {
            keel_gateway::admin_cli::run_admin_cli(D::COMMAND, args.split_off(1)).map_err(Runtime)
        }
        Some("master") => parse_master_subcmd::<D>(args.split_off(1))
            .map_err(Arguments)?
            .map_or(Ok(()), |cfg| serve::<D>(Serving::master(cfg), false)),
        Some("node") => parse_node_subcmd::<D>(args.split_off(1))
            .map_err(Arguments)?
            .map_or(Ok(()), |cfg| serve::<D>(Serving::node(cfg), true)),
        Some("gateway") => parse_gateway_subcmd::<D>(args.split_off(1))
            .map_err(Arguments)?
            .map_or(Ok(()), |cfg| serve::<D>(Serving::gateway(cfg), false)),
        Some("all-in-one") => parse_all_in_one_subcmd::<D>(args.split_off(1))
            .map_err(Arguments)?
            .map_or(Ok(()), |cfg| serve::<D>(Serving::standalone(cfg), true)),
        Some(other) => Err(Arguments(format!("unknown subcommand '{other}'"))),
        None => Err(Arguments("expected a serving subcommand".into())),
    }
}

/// Default batch ceiling for queuing a dependent `SpecDraft` behind an in-flight
/// `SpecVerify` when the engine negotiates `vendor.keel.spec_depth2_draft`.
const DEFAULT_SPEC_DEPTH2_CHAIN_MAX_MEMBERS: usize = 128;
const DEFAULT_SUFFIX_DRAFT_MAX_TOKENS: u16 = 5;

fn serve<D: Deployment>(service: Serving, hosts_replicas: bool) -> Result<(), ServeError> {
    let env_override = std::env::var_os("KEEL_SUFFIX_DRAFT_MAX_TOKENS").is_some()
        || std::env::var_os("KEEL_SUFFIX_POLICY").is_some()
        || std::env::var_os("KEEL_SPEC_DEPTH2_DRAFT").is_some();
    let service = if hosts_replicas && (env_override || D::BACKEND != "native_vllm") {
        service.speculation(speculation_from_env()?)
    } else {
        service
    };
    PROCESS_STOP
        .set(service.shutdown_handle())
        .map_err(|_| ServeError::Runtime("serving CLI already owns process signals".into()))?;
    install_signal_handlers();
    service.recording(Recording::Service).start()?.join()
}

fn parse_spec_depth2_draft(value: Option<&str>) -> Result<usize, ServeError> {
    let Some(raw) = value.map(str::trim).filter(|v| !v.is_empty()) else {
        return Ok(DEFAULT_SPEC_DEPTH2_CHAIN_MAX_MEMBERS);
    };
    if raw.eq_ignore_ascii_case("false")
        || raw.eq_ignore_ascii_case("no")
        || raw.eq_ignore_ascii_case("off")
    {
        return Ok(0);
    }
    if raw == "1"
        || raw.eq_ignore_ascii_case("true")
        || raw.eq_ignore_ascii_case("yes")
        || raw.eq_ignore_ascii_case("on")
    {
        return Ok(DEFAULT_SPEC_DEPTH2_CHAIN_MAX_MEMBERS);
    }
    raw.parse::<usize>().map_err(|_| {
        ServeError::Arguments(
            "KEEL_SPEC_DEPTH2_DRAFT must be 0, 1, a boolean, or a non-negative integer".into(),
        )
    })
}

fn parse_suffix_draft_max_tokens(value: Option<&str>) -> Result<u16, ServeError> {
    let Some(raw) = value.map(str::trim).filter(|v| !v.is_empty()) else {
        return Ok(DEFAULT_SUFFIX_DRAFT_MAX_TOKENS);
    };
    if raw.eq_ignore_ascii_case("false")
        || raw.eq_ignore_ascii_case("no")
        || raw.eq_ignore_ascii_case("off")
    {
        return Ok(0);
    }
    raw.parse::<u16>()
        .map_err(|_| ServeError::Arguments("KEEL_SUFFIX_DRAFT_MAX_TOKENS must be a u16".into()))
}

fn adaptive_suffix(value: &str) -> Result<bool, ServeError> {
    match value.trim() {
        "static" => Ok(false),
        "adaptive" => Ok(true),
        _ => Err(ServeError::Arguments(
            "KEEL_SUFFIX_POLICY must be static or adaptive".into(),
        )),
    }
}

fn speculation_from_env() -> Result<keel_engine::SpeculationOptions, ServeError> {
    let suffix_max_tokens = match std::env::var("KEEL_SUFFIX_DRAFT_MAX_TOKENS") {
        Ok(value) => parse_suffix_draft_max_tokens(Some(&value))?,
        Err(std::env::VarError::NotPresent) => DEFAULT_SUFFIX_DRAFT_MAX_TOKENS,
        Err(_) => {
            return Err(ServeError::Arguments(
                "invalid KEEL_SUFFIX_DRAFT_MAX_TOKENS".into(),
            ));
        }
    };
    let chain_max_members = match std::env::var("KEEL_SPEC_DEPTH2_DRAFT") {
        Ok(value) => parse_spec_depth2_draft(Some(&value))?,
        Err(std::env::VarError::NotPresent) => DEFAULT_SPEC_DEPTH2_CHAIN_MAX_MEMBERS,
        Err(_) => {
            return Err(ServeError::Arguments(
                "invalid KEEL_SPEC_DEPTH2_DRAFT".into(),
            ));
        }
    };
    let adaptive_suffix = match std::env::var("KEEL_SUFFIX_POLICY") {
        Ok(value) => adaptive_suffix(&value)?,
        Err(std::env::VarError::NotPresent) => false,
        Err(_) => return Err(ServeError::Arguments("invalid KEEL_SUFFIX_POLICY".into())),
    };
    Ok(keel_engine::SpeculationOptions {
        adaptive_suffix,
        suffix_max_tokens,
        chain_max_members,
    })
}

#[cfg(test)]
mod speculation_tests {
    use super::*;

    #[test]
    fn suffix_policy_requires_an_explicit_mode() {
        assert!(!adaptive_suffix("static").unwrap());
        assert!(adaptive_suffix("adaptive").unwrap());
        assert!(adaptive_suffix("").is_err());
        assert!(adaptive_suffix("unknown").is_err());
    }

    #[test]
    fn parse_spec_depth2_draft_defaults_and_overrides() {
        assert_eq!(
            parse_spec_depth2_draft(None).unwrap(),
            DEFAULT_SPEC_DEPTH2_CHAIN_MAX_MEMBERS
        );
        assert_eq!(
            parse_spec_depth2_draft(Some("")).unwrap(),
            DEFAULT_SPEC_DEPTH2_CHAIN_MAX_MEMBERS
        );
        assert_eq!(
            parse_spec_depth2_draft(Some("1")).unwrap(),
            DEFAULT_SPEC_DEPTH2_CHAIN_MAX_MEMBERS
        );
        assert_eq!(
            parse_spec_depth2_draft(Some("true")).unwrap(),
            DEFAULT_SPEC_DEPTH2_CHAIN_MAX_MEMBERS
        );
        assert_eq!(parse_spec_depth2_draft(Some("0")).unwrap(), 0);
        assert_eq!(parse_spec_depth2_draft(Some("false")).unwrap(), 0);
        assert_eq!(
            parse_suffix_draft_max_tokens(None).unwrap(),
            DEFAULT_SUFFIX_DRAFT_MAX_TOKENS
        );
        assert_eq!(
            parse_suffix_draft_max_tokens(Some("")).unwrap(),
            DEFAULT_SUFFIX_DRAFT_MAX_TOKENS
        );
        assert_eq!(parse_suffix_draft_max_tokens(Some("0")).unwrap(), 0);
        assert_eq!(parse_suffix_draft_max_tokens(Some("off")).unwrap(), 0);
        assert_eq!(parse_suffix_draft_max_tokens(Some("4")).unwrap(), 4);
        assert_eq!(parse_spec_depth2_draft(Some("off")).unwrap(), 0);
        assert_eq!(parse_spec_depth2_draft(Some("16")).unwrap(), 16);
        assert_eq!(parse_spec_depth2_draft(Some("128")).unwrap(), 128);
        assert!(parse_spec_depth2_draft(Some("invalid")).is_err());
    }
}
