//! The CLI sends only structured, percent-encoded filters to the master.
use super::{AdminHttpClient, Value, json, next_arg, parse_u64, percent_encode_segment};
use std::collections::HashSet;

const SETTINGS: &str = "/admin/v1/observability";

pub(super) fn command(
    client: &AdminHttpClient,
    cmd: &str,
    args: Vec<String>,
) -> Result<(u16, String), String> {
    let (method, path, body) = match (cmd, args.as_slice()) {
        ("metrics", []) => ("GET", "/metrics".to_owned(), None),
        ("observability", []) => ("GET", SETTINGS.to_owned(), None),
        ("observability", [mode]) if mode == "reset" => {
            ("PATCH", SETTINGS.to_owned(), Some("{}".to_owned()))
        }
        ("observability", [mode, options @ ..]) if mode == "set" => (
            "PATCH",
            SETTINGS.to_owned(),
            Some(tuning(options)?.to_string()),
        ),
        ("observability", _) => {
            return Err("usage: admin observability [set OPTIONS | reset]".into());
        }
        ("metrics", _) => return Err("usage: admin metrics".into()),
        ("diagnostics", [mode]) if mode == "dump" => return dump(client),
        ("diagnostics", _) => return Err("usage: admin diagnostics dump".into()),
        _ => ("GET", query(cmd, args)?, None),
    };
    client
        .request(method, &path, body.as_deref())
        .map_err(|e| format!("admin {cmd}: {e}"))
}

fn query(cmd: &str, args: Vec<String>) -> Result<String, String> {
    let mut args = args.into_iter();
    let mut path = if cmd == "request" {
        let id = next_arg(&mut args, "request ID")?;
        if id.len() != 32 || !id.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("expected a 32-digit hexadecimal request ID".into());
        }
        format!("/admin/v1/requests/{id}")
    } else {
        format!("/admin/v1/{cmd}")
    };
    let mut seen = HashSet::new();
    while let Some(flag) = args.next() {
        let (key, value) = match flag.as_str() {
            "--active" if cmd == "requests" => ("active".to_owned(), "true".to_owned()),
            "--stalled-for" | "--older-than" if cmd == "requests" => {
                let duration = super::management::duration_ms(&next_arg(&mut args, &flag)?)?
                    .checked_mul(1000)
                    .ok_or("duration out of range")?;
                if flag == "--stalled-for" {
                    ("stalled_for_us".to_owned(), duration.to_string())
                } else {
                    let now = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map_err(|e| e.to_string())?
                        .as_micros();
                    (
                        "before_us".to_owned(),
                        now.saturating_sub(u128::from(duration)).max(1).to_string(),
                    )
                }
            }
            "--source" | "--node" | "--limit" | "--model" | "--tier" | "--component"
            | "--event" | "--level" | "--stage" | "--outcome" | "--since-us" | "--before-us"
            | "--request-id" => {
                let value = next_arg(&mut args, &flag)?;
                if value.is_empty() || value.starts_with("--") {
                    return Err(format!("missing value for {flag}"));
                }
                (flag[2..].replace('-', "_"), value)
            }
            _ => return Err(format!("invalid option {flag} for admin {cmd}")),
        };
        if key == "request_id" && cmd == "request" || !seen.insert(key.clone()) {
            return Err(format!("duplicate option {flag}"));
        }
        path.push(if seen.len() == 1 { '?' } else { '&' });
        path.push_str(&key);
        path.push('=');
        path.push_str(&percent_encode_segment(&value));
    }
    if (seen.contains("node") || seen.contains("stalled_for_us")) && !seen.contains("active") {
        return Err("use --active with --node or --stalled-for".into());
    }
    Ok(path)
}

fn tuning(args: &[String]) -> Result<Value, String> {
    let mut args = args.iter().cloned();
    let mut body = json!({});
    while let Some(flag) = args.next() {
        let value = next_arg(&mut args, &flag)?;
        if value.is_empty() || value.starts_with("--") {
            return Err(format!("missing value for {flag}"));
        }
        let (field, value) = match flag.as_str() {
            "--component" => ("component", json!(value)),
            "--level" => ("level", json!(value)),
            "--request-id" => ("request_id", json!(value)),
            "--sample-ratio" => {
                let v = value
                    .parse::<f64>()
                    .ok()
                    .filter(|v| (0.0..=1.0).contains(v))
                    .ok_or("expected a sample ratio in [0,1]")?;
                ("sample_ratio", json!(v))
            }
            "--duration" => {
                let (digits, factor) = [("s", 1), ("m", 60), ("h", 3600)]
                    .into_iter()
                    .find_map(|(suffix, factor)| value.strip_suffix(suffix).map(|n| (n, factor)))
                    .ok_or("use an integer with s, m or h for --duration")?;
                let seconds = parse_u64(digits, &flag)?
                    .checked_mul(factor)
                    .filter(|n| (1..=86400).contains(n))
                    .ok_or("duration must be 1s to 24h")?;
                ("duration_secs", json!(seconds))
            }
            _ => return Err(format!("invalid observability option {flag}")),
        };
        if body.get(field).is_some() {
            return Err(format!("duplicate option {flag}"));
        }
        body[field] = value;
    }
    if !["level", "sample_ratio", "request_id"]
        .iter()
        .any(|field| body.get(field).is_some())
    {
        return Err("supply --level, --sample-ratio or --request-id".into());
    }
    Ok(body)
}

fn dump(client: &AdminHttpClient) -> Result<(u16, String), String> {
    let mut body = json!({});
    let mut status = 200;
    for (key, path) in [
        ("observability", SETTINGS),
        ("cluster", "/admin/v1/cluster"),
        ("active", "/admin/v1/requests?active=true"),
        ("incidents", "/admin/v1/incidents"),
        ("events", "/admin/v1/events"),
    ] {
        match client.request("GET", path, None) {
            Ok((200, text)) => {
                body[key] =
                    serde_json::from_str(&text).map_err(|e| format!("invalid {key}: {e}"))?
            }
            response => {
                status = 503;
                body[key] =
                    json!({"unavailable":true,"http_status":response.ok().map(|(code,_)|code)});
            }
        }
    }
    Ok((status, body.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn args(text: &str) -> Vec<String> {
        text.split_whitespace().map(str::to_owned).collect()
    }
    #[test]
    fn routes_escape_filter_values() {
        assert_eq!(
            query(
                "requests",
                args("--active --model demo/foo&tier=test --limit 4")
            )
            .unwrap(),
            "/admin/v1/requests?active=true&model=demo%2Ffoo%26tier%3Dtest&limit=4"
        );
        assert_eq!(
            query("requests", args("--active --node 42 --stalled-for 3s")).unwrap(),
            "/admin/v1/requests?active=true&node=42&stalled_for_us=3000000"
        );
        assert!(query("request", args("abc")).is_err());
        assert!(query("requests", args("--tier x --tier y")).is_err());
        assert!(query("logs", args("--active")).is_err());
    }
    #[test]
    fn temporary_settings_are_typed_and_explicit() {
        assert_eq!(
            tuning(&args(
                "--level debug --component gateway --duration 5m --sample-ratio 0.5"
            ))
            .unwrap(),
            json!({"level":"debug","component":"gateway","duration_secs":300,"sample_ratio":0.5})
        );
        for input in [
            "",
            "--level debug --duration 0s",
            "--sample-ratio NaN",
            "--sample-ratio 2",
            "--request-id",
            "--duration 60s",
            "--level warn --level debug",
        ] {
            assert!(tuning(&args(input)).is_err(), "{input}");
        }
    }
}
