//! Bounded master-side reads. Keep remote history waits separate from live
//! inspection so a database outage cannot consume all query slots.
use super::{AdminHttpResponse as Response, ParsedRequest, hex_val};
use keel_history::History;
use keel_observability::{self as obs, Event, Query, Tuning, View};
use keel_runtime::sync::Semaphore;
use serde_json::json;
use std::collections::HashSet;
use std::sync::{Arc, mpsc::TryRecvError};
use std::time::Duration;

const SETTINGS: &str = "/admin/v1/observability";
const REQUESTS: &str = "/admin/v1/requests";
const LOGS: &str = "/admin/v1/logs";
const INCIDENTS: &str = "/admin/v1/incidents";
const METRICS: &str = "/metrics";
const DETAIL: &str = "/admin/v1/requests/";

static LOCAL_READS: Semaphore = Semaphore::new(8);
static HISTORY_READS: Semaphore = Semaphore::new(4);
static REPORT_READS: Semaphore = Semaphore::new(2);
static CONTROL: Semaphore = Semaphore::new(4);

pub(super) struct Access {
    pub history: Option<Arc<History>>,
}

fn report_name(path: &str) -> Option<&'static str> {
    let suffix = path.strip_prefix("/admin/v1/")?;
    obs::REPORTS.iter().copied().find(|n| *n == suffix)
}
pub(super) fn matches(path: &str) -> bool {
    matches!(path, SETTINGS | REQUESTS | LOGS | INCIDENTS | METRICS)
        || path.starts_with(DETAIL)
        || report_name(path).is_some()
}

pub(super) fn mutation(req: &ParsedRequest) -> Option<Event> {
    if !obs::enabled() || !matches!(req.method.as_str(), "PATCH" | "POST" | "DELETE") {
        return None;
    }
    // Paths and bodies may contain tenant, configuration or credential values.
    let action = match req.path() {
        SETTINGS => "observability",
        "/admin/v1/runtime" => "runtime",
        "/admin/v1/runtime/reset" => "runtime.reset",
        "/admin/v1/runtime/rollback" => "runtime.rollback",
        "/admin/v1/replicas/resource" => "replica.resource",
        "/admin/v1/loans" => "loan.submit",
        p if p.starts_with("/admin/v1/loans/") && p.ends_with("/recall") => "loan.recall",
        "/admin/v1/replicas/role" => "replica.role",
        path if path.starts_with("/admin/v1/operations/") => "operation",
        path if path.starts_with("/admin/v1/nodes/") => match path.rsplit('/').next()? {
            "cordon" => "node.cordon",
            "resume" => "node.resume",
            "pause" => "node.pause",
            "drain" => "node.drain",
            "start-workload" => "node.start",
            "stop-workload" => "node.stop",
            "restart-workload" => "node.restart",
            "shutdown" => "node.shutdown",
            "migrate-kv" => "node.migrate",
            _ if req.method == "DELETE" => "node.deregister",
            _ => return None,
        },
        _ => return None,
    };
    Some(
        Event::new("admin", "admin.mutation")
            .audit()
            .text("action", action),
    )
}

enum Read {
    Status,
    Metrics,
    Report(&'static str, Box<Query>),
    Page(Box<Query>, bool),
}

impl Access {
    pub async fn respond(&self, req: ParsedRequest, timeout: Duration) -> Response {
        let path = req.path();
        let params = req.target.split_once('?').map_or("", |(_, s)| s);
        if matches!(path, SETTINGS | METRICS) && !params.is_empty() {
            return Response::error(400, "unexpected query parameters");
        }
        if path == SETTINGS && req.method == "PATCH" {
            return self.update(&req.body);
        }
        if req.method != "GET" {
            return Response::error(405, "GET required for observability reads");
        }
        if !req.body.is_empty() {
            return Response::error(400, "GET does not accept a body");
        }
        let read = match path {
            SETTINGS => Read::Status,
            METRICS => Read::Metrics,
            _ if report_name(path).is_some() => match parse(LOGS, params) {
                Ok((q, false)) => {
                    let report = report_name(path).unwrap();
                    if report == "series"
                        && params.split('&').filter(|p| !p.is_empty()).any(|p| {
                            !matches!(
                                p.split('=').next(),
                                Some("before_us" | "since_us" | "source")
                            )
                        })
                    {
                        return Response::error(400, "series accepts only time bounds");
                    }
                    if matches!(report, "requests/stats" | "cache/stats") && q.cursor.is_some() {
                        return Response::error(400, "aggregate reports do not use cursors");
                    }
                    Read::Report(report, Box::new(q))
                }
                Ok((_, true)) => return Response::error(400, "reports require memory"),
                Err(e) => return Response::error(400, e),
            },
            _ => match parse(path, params) {
                Ok((query, history)) => Read::Page(Box::new(query), history),
                Err(error) => return Response::error(400, error),
            },
        };
        let slots = match read {
            Read::Page(_, true) => &HISTORY_READS,
            Read::Report(..) => &REPORT_READS,
            Read::Page(_, false) => &LOCAL_READS,
            _ => &CONTROL,
        };
        let Ok(permit) = slots.try_acquire(1) else {
            return Response::error(429, "too many concurrent observation queries");
        };
        let mut response = keel_runtime::timeout(timeout, self.read(read))
            .await
            .unwrap_or_else(|_| Response::error(504, "observation query timed out"));
        // Slow clients also hold memory. Release only after the socket write.
        response._observation_slot = Some(permit);
        response
    }

    fn update(&self, body: &[u8]) -> Response {
        if body.len() > 2048 {
            return Response::error(413, "observability settings exceed 2048 bytes");
        }
        let Ok(serde_json::Value::Object(fields)) = serde_json::from_slice(body) else {
            return Response::error(400, "expected a settings object");
        };
        if fields.values().any(serde_json::Value::is_null) {
            return Response::error(400, "omit unset options or send {} to reset");
        }
        let Ok(settings) = serde_json::from_slice::<Tuning>(body) else {
            return Response::error(400, "invalid observability settings");
        };
        if settings.request_id.as_deref().is_some_and(|v| !valid_id(v))
            || settings.component.as_deref().is_some_and(|v| {
                !valid_filter(v)
                    || v.len() > 64
                    || !v
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
            })
            || settings
                .duration_secs
                .is_some_and(|v| !(1..=86400).contains(&v))
            || settings
                .sample_ratio
                .is_some_and(|v| !(0.0..=1.0).contains(&v))
            || (!fields.is_empty()
                && settings.level.is_none()
                && settings.sample_ratio.is_none()
                && settings.request_id.is_none())
            || settings.component.is_some() && settings.level.is_none()
        {
            return Response::error(400, "invalid observability override");
        }
        match obs::tune(settings) {
            Ok(()) => Response::json(200, &json!({"ok":true})),
            Err(_) => Response::error(400, "unsupported observability settings"),
        }
    }

    async fn read(&self, read: Read) -> Response {
        let task = match read {
            Read::Metrics => {
                let history = self.history.clone();
                keel_runtime::spawn_blocking(move || {
                    use std::fmt::Write;
                    let mut metrics = obs::metrics();
                    if let Some(history) = history {
                        let stats = history.stats();
                        for key in [
                            "written",
                            "dropped",
                            "write_errors",
                            "read_errors",
                            "spool_errors",
                            "read_rejections",
                        ] {
                            if let Some(n) = stats[key].as_u64() {
                                let _ = writeln!(metrics, "keel_history_{key}_total {n}");
                            }
                        }
                        for key in ["queued_bytes", "pending_disk_bytes", "last_success_us"] {
                            if let Some(n) = stats[key].as_u64() {
                                let _ = writeln!(metrics, "keel_history_{key} {n}");
                            }
                        }
                        for key in ["writer_alive", "reader_alive"] {
                            let alive = u8::from(stats[key].as_bool().unwrap_or(false));
                            let _ = writeln!(metrics, "keel_history_{key} {alive}");
                        }
                    }
                    Response {
                        status: 200,
                        content_type: "text/plain; version=0.0.4; charset=utf-8",
                        body: metrics.into_bytes().into(),
                        _observation_slot: None,
                    }
                })
            }
            Read::Status => {
                let history = self.history.clone();
                keel_runtime::spawn_blocking(move || {
                    let mut status = obs::status();
                    status["history_enabled"] = json!(history.is_some());
                    if let Some(history) = history {
                        status["history"] = history.stats();
                    }
                    Response::json(200, &status)
                })
            }
            Read::Report(name, query) => {
                keel_runtime::spawn_blocking(move || match obs::report(name, *query) {
                    Ok(value) => Response::json(200, &value),
                    Err(_) => Response::error(503, "report unavailable"),
                })
            }
            Read::Page(query, false) => {
                let detail = query.view == View::Detail;
                let id = query.request_id.clone();
                keel_runtime::spawn_blocking(move || match obs::query(*query) {
                    Ok(page) => {
                        let mut result = page.envelope(detail);
                        if detail && let Some(active) = obs::active_snapshot(&id) {
                            result["active"] = json!(*active);
                        }
                        Response::json(200, &result)
                    }
                    Err(_) => Response::error(503, "live observation query unavailable"),
                })
            }
            Read::Page(query, true) => {
                let Some(history) = &self.history else {
                    return Response::error(404, "history is disabled");
                };
                let detail = query.view == View::Detail;
                let Ok(reply) = history.query(*query) else {
                    return Response::error(503, "history queue unavailable");
                };
                // The database has its own bounded worker pool. Do not reserve a
                // shared blocking worker while waiting for the remote response.
                let page = loop {
                    match reply.try_recv() {
                        Ok(Ok(page)) => break page,
                        Ok(Err(_)) | Err(TryRecvError::Disconnected) => {
                            return Response::error(503, "history read failed");
                        }
                        Err(TryRecvError::Empty) => {
                            keel_runtime::sleep(Duration::from_millis(5)).await
                        }
                    }
                };
                keel_runtime::spawn_blocking(move || Response::json(200, &page.envelope(detail)))
            }
        };
        task.await
            .unwrap_or_else(|_| Response::error(503, "observation worker unavailable"))
    }
}

fn valid_id(value: &str) -> bool {
    value.len() == 32
        && value.bytes().all(|b| b.is_ascii_hexdigit())
        && value.bytes().any(|b| b != b'0')
}

fn valid_filter(value: &str) -> bool {
    !value.is_empty() && value.len() <= 128 && !value.chars().any(char::is_control)
}

fn decode(value: &str) -> Result<String, &'static str> {
    let mut bytes = value.bytes();
    let mut decoded = Vec::with_capacity(value.len());
    let digit = |bytes: &mut std::str::Bytes<'_>| {
        bytes
            .next()
            .and_then(hex_val)
            .ok_or("invalid percent encoding")
    };
    while let Some(b) = bytes.next() {
        decoded.push(match b {
            b'%' => digit(&mut bytes)? * 16 + digit(&mut bytes)?,
            b'+' => b' ',
            _ => b,
        });
    }
    String::from_utf8(decoded).map_err(|_| "non-UTF8 parameter")
}

fn parse(path: &str, params: &str) -> Result<(Query, bool), &'static str> {
    if params.len() > 4096 {
        return Err("query exceeds 4096 bytes");
    }
    let mut query = Query {
        limit: 100,
        ..Default::default()
    };
    query.view = match path {
        REQUESTS => View::Requests,
        LOGS => View::Logs,
        INCIDENTS => View::Incidents,
        _ => {
            let id = path
                .strip_prefix(DETAIL)
                .filter(|s| valid_id(s))
                .ok_or("invalid request ID")?;
            query.request_id = id.to_ascii_lowercase();
            View::Detail
        }
    };
    let mut history = false;
    let mut seen = HashSet::new();
    for pair in params.split('&').filter(|p| !p.is_empty()) {
        let (name, raw) = pair.split_once('=').ok_or("expected name=value")?;
        let name = decode(name)?;
        let value = decode(raw)?;
        if !valid_filter(&value) || !seen.insert(name.clone()) {
            return Err("invalid or duplicate filter");
        }
        match name.as_str() {
            "active" if query.view == View::Requests => {
                query.active = value.parse().map_err(|_| "invalid active flag")?
            }
            "source" if value == "history" || value == "memory" => history = value == "history",
            "limit" => query.limit = value.parse().map_err(|_| "invalid limit")?,
            "before_us" => query.before_us = value.parse().map_err(|_| "invalid before_us")?,
            "since_us" => query.since_us = value.parse().map_err(|_| "invalid since_us")?,
            "node" => query.node = value,
            "stalled_for_us" => {
                query.stalled_for_us = value.parse().map_err(|_| "invalid stalled_for_us")?
            }
            "cursor" => {
                let mut parts = value.split('.');
                let ts = parts
                    .next()
                    .and_then(|s| s.parse().ok())
                    .ok_or("invalid cursor")?;
                let seq = parts
                    .next()
                    .and_then(|s| s.parse().ok())
                    .ok_or("invalid cursor")?;
                let id = parts
                    .next()
                    .filter(|s| valid_id(s))
                    .ok_or("invalid cursor")?;
                if parts.next().is_some() {
                    return Err("invalid cursor");
                }
                query.cursor = Some((ts, seq, id.into()));
            }
            key if obs::filter_key(key) => {
                if (key.starts_with("min_")
                    || matches!(
                        key,
                        "prefill_node"
                            | "decode_node"
                            | "replica"
                            | "http_status"
                            | "runtime_revision"
                    ))
                    && value.parse::<u64>().is_err()
                {
                    return Err("invalid numeric filter");
                }
                if matches!(key, "retry" | "frontier_hit") && value.parse::<bool>().is_err() {
                    return Err("invalid boolean filter");
                }
                query.filters.insert(name, value);
            }
            "component" => query.component = value,
            "level" => query.level = value,
            "event" => query.event = value,
            "model" => query.model = value,
            "tier" => query.tier = value,
            "outcome" => query.outcome = value,
            "stage" => query.stage = value,
            "request_id" if query.view != View::Detail && valid_id(&value) => {
                query.request_id = value.to_ascii_lowercase()
            }
            _ => return Err("unknown or invalid query parameter"),
        }
    }
    if !(1..=1000).contains(&query.limit) {
        return Err("limit must be 1..1000");
    }
    if query.before_us > 0 && query.since_us >= query.before_us {
        return Err("since_us must precede before_us");
    }
    if !query.active && (seen.contains("node") || seen.contains("stalled_for_us")) {
        return Err("node and stalled_for_us require active requests");
    }
    if query.active && history {
        return Err("active requests require memory");
    }
    Ok((query, history))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_filters_and_id_survive_query_decoding() {
        let (q, history) = parse(
            REQUESTS,
            "active=true&limit=7&model=Keel+Demo%2B%2F2&tier=fast&before_us=5&since_us=2",
        )
        .unwrap();
        assert!(!history && q.active);
        assert_eq!((q.limit, q.since_us, q.before_us), (7, 2, 5));
        assert_eq!(q.model, "Keel Demo+/2");
        assert_eq!(q.tier, "fast");
        let (q, _) = parse(REQUESTS, "active=true&node=42&stalled_for_us=12000000").unwrap();
        assert_eq!(q.node, "42");
        assert_eq!(q.stalled_for_us, 12000000);
        let (q, history) = parse(
            "/admin/v1/requests/0123456789ABCDEF0123456789ABCDEF",
            "source=history",
        )
        .unwrap();
        assert!(history);
        assert_eq!(q.request_id, "0123456789abcdef0123456789abcdef");
        assert_eq!(q.view, View::Detail);
    }
    #[test]
    fn ambiguous_or_unbounded_queries_do_not_reach_storage() {
        for params in [
            "limit=0",
            "limit=1001",
            "limit=5&%6cimit=1",
            "source=other",
            "node=1",
            "stalled_for_us=10",
            "tier=%",
            "tier=%ff",
            "stage=%00",
            "source=history&active=true",
            "before_us=5&since_us=5",
            "query=sql",
            "request_id=123",
        ] {
            assert!(parse(REQUESTS, params).is_err(), "{params}");
        }
        assert!(parse(LOGS, "active=true").is_err());
        assert!(
            parse(
                "/admin/v1/requests/0123456789abcdef0123456789abcdef",
                "request_id=0123456789abcdef0123456789abcdef"
            )
            .is_err()
        );
    }
}
