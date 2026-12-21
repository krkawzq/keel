//! Cluster administration commands shared by serving binaries.
mod management;
mod observability;

use crate::AdminHttpClient;
use keel_router::ReplicaRole;
use serde_json::{Value, json};
use std::fs;

fn print_admin_usage(program: &str) {
    println!(
        "\
{program} admin — Cluster control-plane CLI

USAGE:
    {program} admin [--master-http <URL>] <SUBCOMMAND> [OPTIONS]

GLOBAL OPTIONS:
    --master-http <URL>         Master Admin HTTP base URL (default: http://127.0.0.1:19080)
    -h, --help                  Print this help message

SUBCOMMANDS:
    runtime                     Read master runtime configuration and revision
    runtime nodes               Read node tuning acknowledgments
    runtime hooks               Read hook delivery status
    runtime plan <revision> <node-id>   Preview a template assignment
    runtime validate|apply <revision> <changes.json>
    runtime rollback|reset <revision>
    delivery                    Show local gateway delivery metrics by tier
    status                      Show cluster status (nodes, queues, active requests)
    chunk-cache [worker]        Show token cache directory or one worker by process name
    nodes                       List all cluster nodes
    node <id>                   Show status for one node (numeric NodeId or node name)
    health|dependencies <node>  Show eligibility or dependencies for one node
    operations                  List recent and pending management operations
    operation <id> [--watch] [--expected-epoch E]
    cancel-operation <id> [--wait] [--expected-epoch E]
    events [--follow] [--after SEQUENCE] [--epoch E]
    retired-nodes               Show retirement reports and pending I/O
    migrations                  List cache migrations

OBSERVABILITY:
    requests [--active]         Completed or active request summaries
    Active filters include --node ID, --older-than TIME, --stalled-for TIME.
    request <id>                Trace events for a Keel request ID
    logs | incidents            Recorded events or recent failures and slow requests
    Filter by --model, --tier, --component, --event, --stage, --level, --outcome,
    --request-id, --since-us, --before-us, --limit and --source memory|history.
    metrics                     Prometheus exposition
    diagnostics dump            Master, cluster, active request, incident and event snapshots
    observability               Read recorder and history status
    observability set [--level LEVEL [--component NAME]] [--sample-ratio RATIO]
                      [--request-id ID] [--duration TIME]
    observability reset         Clear the temporary override

NODE ACTIONS:
    cordon <node>               Stop new placement
    pause <node> [--scope compute|all] [--timeout TIME] [--on-timeout ACTION]
    resume <node>               Restore admission
    drain <node> [--preview] [--target paused|workload-stopped|node-shutdown|deregistered]
    stop-workload <node>        Drain to standby
    start-workload <node> [--spec JSON|@file]
    restart-workload <node>     Drain then start a fresh generation
    shutdown <node>             Drain then terminate the agent
    deregister <node>           Remove the node from membership
    migrate-kv <node> [--preview] [--target NODE] [--mode copy|move|evacuate]

    All actions accept --wait, --request-id ID, --expected-epoch E,
    --expected-incarnation I and --expected-generation G. Preview excludes --wait.

DRAIN, STOP, RESTART AND SHUTDOWN:
    --cache retain|evacuate|discard   Cache disposition
    --requests finish|cancel          Finish or immediately cancel admitted work
    --timeout TIME                    Deadline (e.g. 500ms, 30s, 5m, 1h)
    --on-timeout keep-waiting|abort|force

MIGRATION OPTIONS (also for evacuation during drain):
    --max-tier none|gpu|host_local|host_pool|storage:<priority>
    --target-policy auto_fallback|explicit:<tier>
    --include-shared
    --source-replica ID, --source-pool ID, --source-region ID
    --target-node ID, --target-pool ID
    --max-in-flight-batches N, --max-slots-per-batch N
    --max-in-flight-bytes N, --max-batch-bytes N, --bandwidth-bytes-per-sec N

REPLICA ACTIONS:
    resource <replica> <generation> [--lock|--unlock] [--clear-limits]
        [--lock-role|--unlock-role] [--lock-tier|--unlock-tier]
        [--preemptible|--no-preemptible] [--adopt-current]
        [--prefill N] [--decode N] [--prefill-pages N]
                                Lock automatic role changes or replace admission limits.
    role <replica> <generation> <prefill|decode|hybrid> [tier] [--restart]
                                Drain one replica and switch its role. Tier required for decode and hybrid.
    recover <replica> [--force-cold]
                                Clear quarantine and trigger recovery for one replica."
    );
}

fn next_arg(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    args.next()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_u32(val: &str, flag: &str) -> Result<u32, String> {
    val.parse::<u32>()
        .map_err(|e| format!("invalid value '{val}' for {flag}: {e}"))
}

fn parse_u64(val: &str, flag: &str) -> Result<u64, String> {
    val.parse::<u64>()
        .map_err(|e| format!("invalid value '{val}' for {flag}: {e}"))
}

fn percent_encode_segment(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

pub fn run_admin_cli(program: &str, raw_args: Vec<String>) -> Result<(), String> {
    let mut master_http = "http://127.0.0.1:19080".to_owned();
    let mut subcmd: Option<String> = None;
    let mut rest = Vec::new();
    let mut iter = raw_args.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-h" | "--help" if subcmd.is_none() => {
                print_admin_usage(program);
                return Ok(());
            }
            "--master-http" => {
                master_http = next_arg(&mut iter, "--master-http")?;
            }
            other => {
                if subcmd.is_none() && !other.starts_with('-') {
                    subcmd = Some(other.to_owned());
                } else {
                    rest.push(other.to_owned());
                }
            }
        }
    }

    let Some(cmd) = subcmd else {
        print_admin_usage(program);
        return Err("missing admin subcommand".into());
    };

    if rest.iter().any(|a| a == "-h" || a == "--help") {
        print_admin_usage(program);
        return Ok(());
    }

    let client = AdminHttpClient::new(master_http);
    let (status, body) = match cmd.as_str() {
        "requests" | "request" | "logs" | "incidents" | "observability" | "metrics"
        | "diagnostics" => observability::command(&client, &cmd, rest)?,
        "runtime" => {
            let (method,path,body)=match rest.as_slice(){
                []=>("GET","/admin/v1/runtime",None),
                [op] if op=="nodes"=>("GET","/admin/v1/runtime/nodes",None),
                [op] if op=="hooks"=>("GET","/admin/v1/runtime/hooks",None),
                [op,rev,id] if op=="plan"=>("POST","/admin/v1/runtime/plan",Some(json!({"node_id":parse_u32(id,"node-id")?,"expected_revision":parse_u64(rev,"revision")?}).to_string())) ,
                [op,rev,file] if op=="apply" || op=="validate"=>{
                    let changes:Value=serde_json::from_str(&fs::read_to_string(file).map_err(|e|format!("read {file}: {e}"))?).map_err(|e|format!("parse {file}: {e}"))?;
                    let body=json!({"expected_revision":parse_u64(rev,"revision")?,"changes":changes}).to_string();
                    if op=="apply"{("PATCH","/admin/v1/runtime",Some(body))}else{("POST","/admin/v1/runtime/validate",Some(body))}
                }
                [op,rev] if op=="rollback" || op=="reset"=>{
                    let path=if op=="rollback"{"/admin/v1/runtime/rollback"}else{"/admin/v1/runtime/reset"};
                    ("POST",path,Some(json!({"expected_revision":parse_u64(rev,"revision")?}).to_string()))
                }
                _=>return Err("usage: admin runtime [nodes|hooks|validate|apply <revision> <changes.json> | rollback|reset <revision>]".into()),
            };
            client
                .request(method, path, body.as_deref())
                .map_err(|e| format!("runtime: {e}"))?
        }
        "chunk-cache" => {
            let path = match rest.as_slice() {
                [] => "/admin/v1/chunk-cache".to_owned(),
                [name] => format!(
                    "/admin/v1/chunk-cache/workers/{}",
                    percent_encode_segment(name)
                ),
                _ => return Err("usage: admin chunk-cache [worker]".into()),
            };
            client
                .request("GET", &path, None)
                .map_err(|e| format!("chunk cache status: {e}"))?
        }
        "delivery" | "status" | "nodes" | "operations" | "retired-nodes" | "migrations" => {
            if !rest.is_empty() {
                return Err(format!("usage: admin {cmd}"));
            }
            let suffix = if cmd == "status" { "cluster" } else { &cmd };
            client
                .request("GET", &format!("/admin/v1/{suffix}"), None)
                .map_err(|e| format!("admin {cmd}: {e}"))?
        }
        "node" | "health" | "dependencies" => {
            let [node] = rest.as_slice() else {
                return Err(format!("usage: admin {cmd} <node>"));
            };
            let mut path = format!("/admin/v1/nodes/{}", percent_encode_segment(node));
            if cmd != "node" {
                path.push('/');
                path.push_str(&cmd);
            }
            client
                .request("GET", &path, None)
                .map_err(|e| format!("admin {cmd}: {e}"))?
        }
        "cordon" | "resume" | "pause" | "drain" | "shutdown" | "stop-workload"
        | "start-workload" | "restart-workload" | "deregister" | "migrate-kv" => {
            return management::submit(&client, &cmd, rest);
        }
        "operation" | "cancel-operation" => {
            return management::operation(&client, rest, cmd == "cancel-operation");
        }
        "events" => return management::events(&client, rest),
        "resource" => {
            let mut args = rest.into_iter();
            let replica_id = parse_u32(&next_arg(&mut args, "replica")?, "replica")?;
            let expected_generation = parse_u64(&next_arg(&mut args, "generation")?, "generation")?;
            let mut locked = None;
            let mut role_locked = None;
            let mut tier_locked = None;
            let mut preemptible = None;
            let mut adopt_current = false;
            let mut limits = None;
            let mut clear_limits = false;
            while let Some(flag) = args.next() {
                match flag.as_str() {
                    "--lock" | "--unlock" if locked.is_none() => locked = Some(flag == "--lock"),
                    "--lock-role" | "--unlock-role" if role_locked.is_none() => {
                        role_locked = Some(flag == "--lock-role");
                    }
                    "--lock-tier" | "--unlock-tier" if tier_locked.is_none() => {
                        tier_locked = Some(flag == "--lock-tier");
                    }
                    "--preemptible" | "--no-preemptible" if preemptible.is_none() => {
                        preemptible = Some(flag == "--preemptible");
                    }
                    "--adopt-current" if !adopt_current => adopt_current = true,
                    "--clear-limits" if !clear_limits => clear_limits = true,
                    "--prefill" | "--decode" | "--prefill-pages" => {
                        let value = parse_u32(&next_arg(&mut args, &flag)?, &flag)?;
                        let caps = limits
                            .get_or_insert_with(keel_router::resource::AdmissionLimits::default);
                        match flag.as_str() {
                            "--prefill" => caps.prefill = Some(value),
                            "--decode" => caps.decode = Some(value),
                            _ => caps.prefill_pages = Some(value),
                        }
                    }
                    _ => return Err(format!("invalid option {flag} for admin resource")),
                }
            }
            let body = serde_json::to_string(&keel_router::wire::AdminReplicaResourceReq {
                replica_id: keel_router::ReplicaId(replica_id),
                expected_generation,
                locked,
                role_locked,
                tier_locked,
                preemptible,
                adopt_current,
                limits,
                clear_limits,
            })
            .map_err(|e| e.to_string())?;
            client
                .request("POST", "/admin/v1/replicas/resource", Some(&body))
                .map_err(|e| format!("admin resource request failed: {e}"))?
        }
        "role" => {
            let mut args = rest.into_iter();
            let id = parse_u32(&next_arg(&mut args, "replica")?, "replica")?;
            let generation = parse_u64(&next_arg(&mut args, "generation")?, "generation")?;
            let role = match next_arg(&mut args, "role")?.as_str() {
                "prefill" => ReplicaRole::Prefill,
                "decode" => ReplicaRole::Decode,
                "hybrid" => ReplicaRole::Hybrid,
                _ => return Err("role must be prefill, decode, or hybrid".into()),
            };
            let tier = if role.can_decode() {
                let tier = next_arg(&mut args, "tier")?;
                if tier.starts_with("--") {
                    return Err("decode and hybrid require a tier".into());
                }
                Some(tier)
            } else {
                None
            };
            let restart = match args.next().as_deref() {
                Some("--restart") if args.next().is_none() => true,
                None => false,
                _ => {
                    return Err(
                        "usage: admin role <replica> <generation> <role> [tier] [--restart]".into(),
                    );
                }
            };
            let body = json!({
                "replica_id": id,
                "expected_generation": generation,
                "restart": restart,
                "role": role,
                "tier": tier,
            })
            .to_string();
            client
                .request("POST", "/admin/v1/replicas/role", Some(&body))
                .map_err(|e| format!("admin role request failed: {e}"))?
        }
        "recover" => {
            let mut args = rest.into_iter();
            let id = parse_u32(&next_arg(&mut args, "replica")?, "replica")?;
            let force_cold = match args.next().as_deref() {
                Some("--force-cold") if args.next().is_none() => true,
                None => false,
                _ => return Err("usage: admin recover <replica> [--force-cold]".into()),
            };
            let body = json!({ "force_cold": force_cold }).to_string();
            client
                .request(
                    "POST",
                    &format!("/admin/v1/replicas/{id}/recover"),
                    Some(&body),
                )
                .map_err(|e| format!("admin recover request failed: {e}"))?
        }
        other => {
            return Err(format!(
                "unknown admin subcommand '{other}' (try: {program} admin --help)"
            ));
        }
    };

    match serde_json::from_str::<Value>(&body) {
        Ok(val) => {
            let pretty = serde_json::to_string_pretty(&val).unwrap_or(body);
            println!("{pretty}");
        }
        Err(_) => {
            println!("{body}");
        }
    }

    if status >= 400 {
        return Err(format!("admin command '{cmd}' failed with HTTP {status}"));
    }
    Ok(())
}
