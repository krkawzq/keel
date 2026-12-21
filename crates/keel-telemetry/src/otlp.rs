//! Optional OTLP/HTTP JSON export. Network waits stay on a separate bounded worker.
use keel_observability::{self as obs, Record};
use serde_json::{Value, json};
use std::{
    sync::mpsc::{self, SyncSender},
    thread,
    time::Duration,
};

pub struct Exporter {
    sender: Option<SyncSender<Vec<Record>>>,
    worker: Option<thread::JoinHandle<()>>,
}

impl Exporter {
    pub fn new(endpoint: &str) -> Result<Self, String> {
        let url = url::Url::parse(endpoint).map_err(|_| "invalid OTLP endpoint")?;
        if !matches!(url.scheme(), "http" | "https")
            || !url.has_host()
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
        {
            return Err("OTLP requires a credential-free HTTP(S) traces endpoint".into());
        }
        let (tx, rx) = mpsc::sync_channel::<Vec<Record>>(32);
        let worker = thread::Builder::new()
            .name("keel-otlp".into())
            .spawn(move || {
                let agent = ureq::AgentBuilder::new()
                    .try_proxy_from_env(false)
                    .redirects(0)
                    .timeout(Duration::from_secs(2))
                    .build();
                while let Ok(mut rows) = rx.recv() {
                    for more in rx.try_iter().take(7) {
                        rows.extend(more);
                    }
                    let spans: Vec<_> = rows.iter().filter_map(span).collect();
                    if spans.is_empty() {
                        continue;
                    }
                    let payload = json!({
                        "resourceSpans": [{
                            "resource": {"attributes":[{"key":"service.name","value":{"stringValue":"keel"}}]},
                            "scopeSpans": [{"scope":{"name":"keel.serving"},"spans":spans}]
                        }]
                    });
                    let ok = agent.post(url.as_str())
                        .set("Content-Type", "application/json")
                        .send_string(&payload.to_string())
                        .is_ok_and(|response| response.status() == 200);
                    let name = if ok { "otlp_exports_total" } else { "otlp_export_errors_total" };
                    obs::count(name, 1);
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(Self {
            sender: Some(tx),
            worker: Some(worker),
        })
    }
    pub fn submit(&self, batch: &[Record]) {
        let sampled: Vec<_> = batch
            .iter()
            .filter(|r| {
                u128::from_str_radix(&r.request_id, 16)
                    .is_ok_and(|id| obs::sampled(id) || obs::incident(r))
            })
            .cloned()
            .collect();
        let n = sampled.len();
        if n != 0 && self.sender.as_ref().unwrap().try_send(sampled).is_err() {
            obs::count("otlp_dropped_total", n as u64)
        }
    }
}
impl Drop for Exporter {
    fn drop(&mut self) {
        self.sender.take();
        if let Some(worker) = self.worker.take() {
            for _ in 0..50 {
                if worker.is_finished() {
                    let _ = worker.join();
                    return;
                }
                thread::sleep(Duration::from_millis(5));
            }
        }
    }
}

fn span(r: &Record) -> Option<Value> {
    let id = u128::from_str_radix(&r.request_id, 16).ok()?;
    let root = format!("{:016x}", (id as u64).max(1));
    let terminal = obs::terminal(r);
    let duration = r
        .fields
        .get(if terminal { "total_us" } else { "duration_us" })
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let mut attributes = vec![
        json!({"key":"keel.source","value":{"stringValue":r.source}}),
        json!({"key":"keel.component","value":{"stringValue":r.component}}),
    ];
    for (key, v) in &r.fields {
        let value = match v {
            Value::String(s) => json!({"stringValue":s}),
            Value::Bool(b) => json!({"boolValue":b}),
            Value::Number(n) if n.is_i64() => json!({"intValue":n.to_string()}),
            Value::Number(n) => json!({"doubleValue":n}),
            _ => continue,
        };
        attributes.push(json!({"key":format!("keel.{key}"),"value":value}));
    }
    let mut span = json!({
        "traceId":r.request_id,"name":r.event,
        "startTimeUnixNano":format!("{}000",r.timestamp_us.saturating_sub(duration)),
        "endTimeUnixNano":format!("{}000",r.timestamp_us),
        "attributes":attributes,"status":{"code":if r.level=="error"||r.event=="request.failed"{2}else{0}}
    });
    if terminal {
        span["spanId"] = root.into();
        span["kind"] = 2.into();
    } else {
        span["spanId"] = format!("{:016x}", (obs::new_id() as u64).max(1)).into();
        span["parentSpanId"] = root.into();
        span["kind"] = 1.into();
    }
    if let (Some(t), Some(s)) = (
        r.fields.get("parent_trace_id"),
        r.fields.get("parent_span_id"),
    ) {
        span["links"] = json!([{"traceId":t,"spanId":s}]);
    }
    Some(span)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terminal_and_stage_share_a_trace_and_keep_the_upstream_link() {
        let mut r = Record {
            timestamp_us: 11_000,
            request_id: format!("{:032x}", obs::new_id()),
            event: "request.started".into(),
            component: "gateway".into(),
            ..Default::default()
        };
        r.fields
            .insert("parent_trace_id".into(), "ab".repeat(16).into());
        r.fields
            .insert("parent_span_id".into(), "cd".repeat(8).into());
        let event = span(&r).unwrap();
        assert_eq!(event["links"][0]["traceId"], "ab".repeat(16));
        r.event = "request.failed".into();
        r.fields.clear();
        r.fields.insert("total_us".into(), 1000.into());
        let root = span(&r).unwrap();
        assert_eq!(root["spanId"], event["parentSpanId"]);
        assert_eq!(root["startTimeUnixNano"], "10000000");
        assert_eq!(root["status"]["code"], 2);
    }
}
