//! Node actions use the same options for a preview and its subsequent submission.
use super::{AdminHttpClient, Value, json, next_arg, parse_u32, parse_u64, percent_encode_segment};
use keel_router::{
    NodeAssignment,
    tier::{
        format_cache_tier, format_migration_target_policy, parse_cache_tier,
        parse_migration_target_policy,
    },
};
use std::{collections::HashSet, fs, thread, time::Duration};

const POLL: Duration = Duration::from_millis(250);

pub(super) fn duration_ms(raw: &str) -> Result<u64, String> {
    let (digits, factor) = [("ms", 1), ("s", 1000), ("m", 60_000), ("h", 3_600_000)]
        .into_iter()
        .find_map(|(suffix, factor)| raw.strip_suffix(suffix).map(|s| (s, factor)))
        .ok_or_else(|| "use an integer with ms, s, m or h".to_owned())?;
    parse_u64(digits, "duration")?
        .checked_mul(factor)
        .ok_or_else(|| format!("duration {raw} exceeds the millisecond range"))
}

fn choice(value: String, flag: &str, options: &[&str]) -> Result<Value, String> {
    if options.contains(&value.as_str()) {
        Ok(Value::String(value))
    } else {
        Err(format!("{flag} expects one of {}", options.join(", ")))
    }
}

fn assignment(raw: String) -> Result<Value, String> {
    let text = match raw.strip_prefix('@') {
        Some(path) => fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?,
        None => raw,
    };
    let spec: NodeAssignment =
        serde_json::from_str(&text).map_err(|e| format!("invalid NodeAssignment: {e}"))?;
    serde_json::to_value(spec).map_err(|e| e.to_string())
}

struct Command {
    method: &'static str,
    path: String,
    body: Value,
    wait: bool,
}

fn node_command(
    name: &str,
    args: Vec<String>,
    resolve: impl Fn(&str) -> Result<u32, String>,
) -> Result<Command, String> {
    let mut args = args.into_iter();
    let node = next_arg(&mut args, "node")?;
    if node.is_empty() || node.starts_with('-') {
        return Err(format!("usage: admin {name} <node> [options]"));
    }
    let drain = matches!(
        name,
        "drain" | "stop-workload" | "restart-workload" | "shutdown"
    );
    let migrate = name == "migrate-kv";
    let mut preview = false;
    let mut wait = false;
    let mut body = json!({});
    let mut migration = json!({});
    let mut seen = HashSet::new();
    while let Some(flag) = args.next() {
        if !seen.insert(flag.clone()) {
            return Err(format!("duplicate option {flag}"));
        }
        let mut value = || {
            args.next()
                .filter(|v| !v.is_empty() && !v.starts_with("--"))
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag.as_str() {
            "--wait" => wait = true,
            "--preview" if name == "drain" || migrate => preview = true,
            "--expected-epoch" | "--request-id" => {
                body[flag[2..].replace('-', "_")] = Value::String(value()?);
            }
            "--expected-incarnation" | "--expected-generation" => {
                body[flag[2..].replace('-', "_")] = json!(parse_u64(&value()?, &flag)?);
            }
            "--scope" if name == "pause" => {
                body["scope"] = choice(value()?, &flag, &["compute", "all"])?
            }
            "--spec" if name == "start-workload" => body["assignment"] = assignment(value()?)?,
            "--timeout" if drain || name == "pause" => {
                body["timeout_ms"] = json!(duration_ms(&value()?)?)
            }
            "--on-timeout" if drain || name == "pause" => {
                body["on_timeout"] = choice(value()?, &flag, &["keep-waiting", "abort", "force"])?;
            }
            "--target" if name == "drain" => {
                body["target"] = choice(
                    value()?,
                    &flag,
                    &[
                        "paused",
                        "workload-stopped",
                        "node-shutdown",
                        "deregistered",
                    ],
                )?;
            }
            "--cache" if drain => {
                body["cache"] = choice(value()?, &flag, &["retain", "evacuate", "discard"])?
            }
            "--requests" if drain => {
                body["requests"] = choice(value()?, &flag, &["finish", "cancel"])?
            }
            "--mode" if migrate => {
                migration["mode"] = choice(value()?, &flag, &["copy", "move", "evacuate"])?
            }
            "--target" if migrate => {
                if !migration["target_node"].is_null() {
                    return Err("specify only one target node".into());
                }
                migration["target_node"] = json!(resolve(&value()?)?);
            }
            _ if migrate || drain => {
                let key = flag.trim_start_matches("--").replace('-', "_");
                migration[&key] = match flag.as_str() {
                    "--max-tier" => Value::String(format_cache_tier(parse_cache_tier(&value()?)?)),
                    "--target-policy" => Value::String(format_migration_target_policy(
                        parse_migration_target_policy(&value()?)?,
                    )),
                    "--include-shared" => {
                        migration["skip_shared_storage"] = Value::Bool(false);
                        continue;
                    }
                    "--target-node" if !migration["target_node"].is_null() => {
                        return Err("specify only one target node".into());
                    }
                    "--source-pool" | "--source-region" | "--source-replica" | "--target-node"
                    | "--target-pool" => json!(parse_u32(&value()?, &flag)?),
                    "--max-in-flight-batches"
                    | "--max-slots-per-batch"
                    | "--max-in-flight-bytes"
                    | "--max-batch-bytes"
                    | "--bandwidth-bytes-per-sec" => {
                        let n = parse_u64(&value()?, &flag)?;
                        if n == 0 {
                            return Err(format!("{flag} must be positive"));
                        }
                        json!(n)
                    }
                    _ => return Err(format!("unknown option '{flag}' for admin {name}")),
                };
            }
            _ => return Err(format!("unknown option '{flag}' for admin {name}")),
        }
    }
    if preview && wait {
        return Err("a preview creates no operation to wait for".into());
    }
    if migration != json!({}) {
        if body["cache"]
            .as_str()
            .is_some_and(|cache| cache != "evacuate")
        {
            return Err("migration options require --cache evacuate".into());
        }
        body["migration"] = migration;
    }
    let base = format!("/admin/v1/nodes/{}", percent_encode_segment(&node));
    let (method, mut path) = if migrate {
        body["node"] = Value::String(node);
        ("POST", "/admin/v1/migrations".to_owned())
    } else if name == "deregister" {
        ("DELETE", base)
    } else {
        ("POST", format!("{base}/{name}"))
    };
    if preview {
        path.push_str("/preview");
    }
    Ok(Command {
        method,
        path,
        body,
        wait,
    })
}

fn request(
    client: &AdminHttpClient,
    method: &str,
    path: &str,
    body: Option<Value>,
) -> Result<Value, String> {
    let body = body.map(|v| v.to_string());
    let (status, text) = client
        .request(method, path, body.as_deref())
        .map_err(|e| format!("{method} {path} failed: {e}"))?;
    if !(200..300).contains(&status) {
        println!("{text}");
        return Err(format!("{method} {path} returned HTTP {status}"));
    }
    serde_json::from_str(&text).map_err(|e| format!("invalid JSON from {path}: {e}"))
}

fn epoch(value: &Value) -> Result<&str, String> {
    value["epoch"]
        .as_str()
        .ok_or_else(|| "missing master epoch in reply".into())
}

fn operation_status(op: &Value, id: u64, expected_epoch: &str) -> Result<Option<bool>, String> {
    if op["id"] != id || epoch(op)? != expected_epoch {
        return Err(format!(
            "operation {id} changed identity, read the cluster snapshot again"
        ));
    }
    match op["state"].as_str() {
        Some("Pending" | "Running" | "Blocked" | "Cancelling") => Ok(None),
        Some("Succeeded") => Ok(Some(true)),
        Some("Cancelled" | "Failed" | "TimedOut") => Ok(Some(false)),
        state => Err(format!("unrecognized state {state:?} for operation {id}")),
    }
}

fn wait_operation(
    client: &AdminHttpClient,
    mut op: Value,
    watch: bool,
    cancelling: bool,
) -> Result<(), String> {
    let id = op["id"].as_u64().ok_or("missing operation id")?;
    let expected = epoch(&op)?.to_owned();
    let path = format!("/admin/v1/operations/{id}");
    let mut last = Value::Null;
    if !watch {
        eprintln!("waiting for operation {id} in epoch {expected}");
    }
    loop {
        let outcome = operation_status(&op, id, &expected)?;
        if watch && last != op {
            println!("{op}");
        }
        if let Some(success) = outcome {
            if !watch {
                println!("{op:#}");
            }
            return if success || (cancelling && op["state"] == "Cancelled") {
                Ok(())
            } else {
                Err(format!("operation {id} ended in {}", op["state"]))
            };
        }
        last = op;
        thread::sleep(POLL);
        op = request(client, "GET", &path, None)?;
    }
}

pub(super) fn submit(client: &AdminHttpClient, cmd: &str, args: Vec<String>) -> Result<(), String> {
    let command = node_command(cmd, args, |target| {
        let path = format!("/admin/v1/nodes/{}", percent_encode_segment(target));
        let node = request(client, "GET", &path, None)?;
        node["node_id"]
            .as_u64()
            .and_then(|id| u32::try_from(id).ok())
            .ok_or_else(|| format!("invalid node_id for {target}"))
    })?;
    let reply = request(client, command.method, &command.path, Some(command.body))?;
    if command.wait {
        wait_operation(client, reply, false, false)
    } else {
        println!("{reply:#}");
        Ok(())
    }
}

pub(super) fn operation(
    client: &AdminHttpClient,
    args: Vec<String>,
    cancel: bool,
) -> Result<(), String> {
    let mut args = args.into_iter();
    let id = parse_u64(&next_arg(&mut args, "operation id")?, "operation id")?;
    let mut expected = None;
    let mut wait = false;
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--expected-epoch" if expected.is_none() => {
                expected = Some(next_arg(&mut args, &flag)?)
            }
            "--watch" if !cancel && !wait => wait = true,
            "--wait" if cancel && !wait => wait = true,
            _ => return Err(format!("invalid operation option {flag}")),
        }
    }
    let path = format!("/admin/v1/operations/{id}");
    let op = if cancel {
        let mut body = json!({});
        if let Some(epoch) = &expected {
            body["expected_epoch"] = json!(epoch);
        }
        request(client, "DELETE", &path, Some(body))?
    } else {
        request(client, "GET", &path, None)?
    };
    if op["id"] != id || expected.as_deref().is_some_and(|e| op["epoch"] != e) {
        return Err(format!(
            "operation {id} changed identity, read the cluster snapshot again"
        ));
    }
    if wait {
        wait_operation(client, op, !cancel, cancel)
    } else {
        println!("{op:#}");
        Ok(())
    }
}

pub(super) fn events(client: &AdminHttpClient, args: Vec<String>) -> Result<(), String> {
    let mut args = args.into_iter();
    let mut after = None;
    let mut current_epoch = None;
    let mut follow = false;
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--after" if after.is_none() => {
                after = Some(parse_u64(&next_arg(&mut args, &flag)?, &flag)?)
            }
            "--epoch" if current_epoch.is_none() => {
                current_epoch = Some(next_arg(&mut args, &flag)?)
            }
            "--follow" if !follow => follow = true,
            _ => return Err(format!("invalid option {flag} for admin events")),
        }
    }
    loop {
        let mut path = String::from("/admin/v1/events");
        if let Some(s) = after {
            path.push_str(&format!("?after={s}"));
        }
        if let Some(e) = current_epoch.as_deref() {
            path.push_str(if after.is_some() {
                "&epoch="
            } else {
                "?epoch="
            });
            path.push_str(&percent_encode_segment(e));
        }
        let mut page = request(client, "GET", &path, None)?;
        if !follow {
            println!("{page:#}");
            return Ok(());
        }
        if page["reset"] == true {
            page = request(client, "GET", "/admin/v1/cluster", None)?;
            println!("{}", json!({"snapshot": &page}));
        } else {
            for event in page["events"].as_array().ok_or("missing events array")? {
                println!("{event}");
            }
        }
        current_epoch = Some(epoch(&page)?.to_owned());
        let next = page["sequence"].as_u64().ok_or("missing event sequence")?;
        if after == Some(next) {
            thread::sleep(POLL);
        }
        after = Some(next);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(name: &str, args: &str) -> Result<Command, String> {
        node_command(
            name,
            args.split_whitespace().map(str::to_owned).collect(),
            |target| {
                assert_eq!(target, "other-node");
                Ok(7)
            },
        )
    }

    #[test]
    fn preview_carries_the_same_constraints_as_a_drain() {
        let args = "a/b --expected-epoch cluster --expected-incarnation 18446744073709551615 \
                    --expected-generation 12 --timeout 5m --on-timeout force --target node-shutdown \
                    --cache evacuate --max-tier host_pool --target-policy explicit:storage:2";
        let preview = parse("drain", &format!("{args} --preview")).unwrap();
        let drain = parse("drain", &format!("{args} --wait")).unwrap();
        assert_eq!(preview.path, "/admin/v1/nodes/a%2Fb/drain/preview");
        assert_eq!(drain.path, "/admin/v1/nodes/a%2Fb/drain");
        assert_eq!(preview.body, drain.body);
        assert!(!preview.wait && drain.wait);
        assert_eq!(
            preview.body,
            json!({
                "expected_epoch":"cluster", "expected_incarnation":u64::MAX,
                "expected_generation":12, "target":"node-shutdown", "timeout_ms":300000,
                "on_timeout":"force", "cache":"evacuate",
                "migration":{"max_tier":"host_pool", "target_policy":"explicit:storage:2"}
            })
        );
    }

    #[test]
    fn target_resolution_and_budgets_apply_to_migration() {
        let m = parse(
            "migrate-kv",
            "local --target other-node --source-region 3 --mode copy \
            --max-in-flight-batches 2 --include-shared --max-batch-bytes 2000000 \
            --bandwidth-bytes-per-sec 5000000000 --preview",
        )
        .unwrap();
        assert_eq!(m.path, "/admin/v1/migrations/preview");
        assert_eq!(
            m.body,
            json!({"node":"local","migration":{
                "mode":"copy","target_node":7,"source_region":3,"max_in_flight_batches":2,
                "skip_shared_storage":false,"max_batch_bytes":2000000,"bandwidth_bytes_per_sec":5000000000u64
            }})
        );
    }

    #[test]
    fn action_defaults_are_resolved_by_master_and_conflicts_are_rejected() {
        assert_eq!(parse("drain", "local").unwrap().body, json!({}));
        assert_eq!(
            parse("pause", "local --scope all --timeout 350ms")
                .unwrap()
                .body,
            json!({"scope":"all","timeout_ms":350})
        );
        assert!(parse("drain", "local --timeout 18446744073709551615h").is_err());
        assert!(parse("drain", "local --cache discard --max-tier gpu").is_err());
        assert!(parse("drain", "local --preview --wait").is_err());
        assert!(parse("migrate-kv", "local --target other-node --target-node 3").is_err());
        assert!(parse("pause", "local --scope compute --scope all").is_err());
        assert!(parse("resume", "local --requests cancel").is_err());
        assert!(parse("migrate-kv", "local --target --wait").is_err());
    }

    #[test]
    fn polling_follows_one_operation_in_one_epoch() {
        let mut op = json!({"id":3, "epoch":"aaa", "state":"Blocked"});
        assert_eq!(operation_status(&op, 3, "aaa"), Ok(None));
        op["state"] = json!("TimedOut");
        assert_eq!(operation_status(&op, 3, "aaa"), Ok(Some(false)));
        op["state"] = json!("Succeeded");
        assert_eq!(operation_status(&op, 3, "aaa"), Ok(Some(true)));
        assert!(operation_status(&op, 3, "bbb").is_err());
        assert!(operation_status(&op, 4, "aaa").is_err());
    }
}
