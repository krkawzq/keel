use super::{Backend, BackendError, validate_query};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use flate2::{Compression, write::GzEncoder};
use keel_observability::{Page, Query, Record, View};
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::io::{Read, Write};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::Duration;
use url::Url;

const DDL: &str = include_str!("../../../deploy/observability/clickhouse.sql");
const MAX_RESPONSE: usize = 16 << 20;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct ClickHouseConfig {
    pub endpoint: String,
    pub database: String,
    pub table: String,
    pub user: String,
    pub password_env: String,
    pub timeout_ms: u64,
    pub create_table: bool,
    pub request_days: u16,
    pub log_days: u16,
    pub trace_days: u16,
    pub incident_days: u16,
    pub audit_days: u16,
}
impl Default for ClickHouseConfig {
    fn default() -> Self {
        Self {
            endpoint: "http://127.0.0.1:8123".into(),
            database: "default".into(),
            table: "keel_events".into(),
            user: "default".into(),
            password_env: String::new(),
            timeout_ms: 3000,
            create_table: true,
            request_days: 90,
            log_days: 30,
            trace_days: 7,
            incident_days: 90,
            audit_days: 180,
        }
    }
}

fn identifier(v: &str) -> bool {
    !v.is_empty() && v.len() <= 128 && v.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
}
impl ClickHouseConfig {
    pub fn validate(&self) -> Result<(), String> {
        let url = Url::parse(&self.endpoint).map_err(|_| "invalid ClickHouse endpoint")?;
        if !matches!(url.scheme(), "http" | "https")
            || !url.has_host()
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
            || url.path() != "/"
            || self.endpoint.contains('@')
            || self.endpoint.bytes().any(|b| b.is_ascii_control())
        {
            return Err("ClickHouse endpoint must be an HTTP(S) origin without credentials".into());
        }
        if !identifier(&self.database)
            || !identifier(&self.table)
            || self.user.is_empty()
            || self.user.contains(':')
            || self.user.len() > 128
            || !self.user.bytes().all(|b| b.is_ascii_graphic())
            || (!self.password_env.is_empty() && !identifier(&self.password_env))
            || !(1..=60_000).contains(&self.timeout_ms)
            || [
                self.request_days,
                self.trace_days,
                self.log_days,
                self.incident_days,
                self.audit_days,
            ]
            .into_iter()
            .any(|d| !(1..=3650).contains(&d))
        {
            return Err("invalid ClickHouse configuration".into());
        }
        Ok(())
    }
}

/// Access is scoped to one preconfigured table. Arbitrary SQL is never
/// accepted at the admin boundary or forwarded from workers.
pub struct ClickHouse {
    config: ClickHouseConfig,
    table: String,
    auth: String,
    agent: ureq::Agent,
    ready: AtomicBool,
}

#[derive(Serialize)]
struct Row<'a> {
    timestamp_us: u64,
    instance: &'a str,
    source: &'a str,
    sequence: u64,
    component: &'a str,
    event: &'a str,
    level: &'a str,
    request_id: &'a str,
    req_id: &'a str,
    model: &'a str,
    tier: &'a str,
    stage: &'a str,
    outcome: &'a str,
    error_code: &'a str,
    total_us: Option<u64>,
    ttft_us: Option<u64>,
    delivery_tps: Option<f64>,
    prompt_tokens: Option<u64>,
    generated_tokens: Option<u64>,
    terminal: u8,
    incident: u8,
    expires_at: u32,
    payload: String,
}

impl ClickHouse {
    pub fn new(config: ClickHouseConfig) -> Result<Self, String> {
        config.validate()?;
        let password = if config.password_env.is_empty() {
            String::new()
        } else {
            let p =
                std::env::var(&config.password_env).map_err(|_| "missing ClickHouse credential")?;
            if p.is_empty() || !p.bytes().all(|c| c.is_ascii_graphic() || c == b' ') {
                return Err("invalid ClickHouse credential".into());
            }
            p
        };
        // Authorization receives sensitive-header treatment in the HTTP
        // client's own debug logging. Never put credentials in query strings.
        let auth = format!(
            "Basic {}",
            STANDARD.encode(format!("{}:{password}", config.user))
        );
        let table = format!("`{}`.`{}`", config.database, config.table);
        let timeout = Duration::from_millis(config.timeout_ms);
        let agent = ureq::AgentBuilder::new()
            .redirects(0)
            .try_proxy_from_env(false)
            .timeout_connect(timeout)
            .timeout(timeout)
            .build();
        Ok(Self {
            ready: AtomicBool::new(!config.create_table),
            table,
            config,
            auth,
            agent,
        })
    }

    fn post(&self, body: &[u8], read: bool) -> Result<Vec<u8>, BackendError> {
        let mut request = self
            .agent
            .post(&self.config.endpoint)
            .set("Authorization", &self.auth)
            .query("wait_end_of_query", "1")
            .query(
                "max_execution_time",
                &self.config.timeout_ms.div_ceil(1000).to_string(),
            );
        if read {
            request = request
                .query("readonly", "1")
                .query("max_result_bytes", &MAX_RESPONSE.to_string());
        }
        let compressed;
        let payload = if body.len() >= 16 << 10 {
            let mut encoder = GzEncoder::new(Vec::new(), Compression::fast());
            encoder.write_all(body).map_err(|_| BackendError::Encode)?;
            compressed = encoder.finish().map_err(|_| BackendError::Encode)?;
            request = request.set("Content-Encoding", "gzip");
            compressed.as_slice()
        } else {
            body
        };
        let resp = request.send_bytes(payload).map_err(|error| match error {
            ureq::Error::Status(401 | 403, _) => BackendError::Unauthorized,
            ureq::Error::Status(429 | 503, _) => BackendError::Overloaded,
            ureq::Error::Status(_, _) => BackendError::Rejected,
            ureq::Error::Transport(_) => BackendError::Transport,
        })?;
        if resp.status() != 200 || resp.header("X-ClickHouse-Exception-Code").is_some() {
            return Err(BackendError::Rejected);
        }
        let limit = if read { MAX_RESPONSE } else { 0 };
        let mut buf = Vec::new();
        resp.into_reader()
            .take(limit as u64 + 1)
            .read_to_end(&mut buf)
            .map_err(|_| BackendError::Transport)?;
        if buf.len() > limit {
            return Err(BackendError::Limit);
        }
        Ok(buf)
    }

    fn initialize(&self) -> Result<(), BackendError> {
        if !self.ready.load(Relaxed) {
            let ddl = DDL.replacen("`default`.`keel_events`", &self.table, 1);
            self.post(ddl.as_bytes(), false)?;
            self.ready.store(true, Relaxed);
        }
        Ok(())
    }

    fn encode<'a>(&self, r: &'a Record) -> Result<Row<'a>, BackendError> {
        let field = |key: &str| {
            r.fields
                .get(key)
                .and_then(|v| v.as_str())
                .unwrap_or_default()
        };
        let terminal = keel_observability::terminal(r);
        let incident = keel_observability::incident(r);
        let c = &self.config;
        let days = if r.level == "audit"
            || r.fields.get("audit").and_then(|v| v.as_bool()) == Some(true)
        {
            c.audit_days
        } else if incident {
            c.incident_days
        } else if terminal {
            c.request_days
        } else if r.request_id.is_empty() {
            c.log_days
        } else {
            c.trace_days
        };
        let expires_at =
            (r.timestamp_us / 1_000_000 + u64::from(days) * 86400).min(u32::MAX as u64) as u32;
        Ok(Row {
            timestamp_us: r.timestamp_us,
            instance: &r.instance,
            source: &r.source,
            sequence: r.sequence,
            component: &r.component,
            event: &r.event,
            level: &r.level,
            request_id: &r.request_id,
            req_id: &r.req_id,
            model: field("model"),
            tier: field("tier"),
            stage: field("stage"),
            outcome: field("outcome"),
            error_code: field("error_code"),
            total_us: r.fields.get("total_us").and_then(|v| v.as_u64()),
            ttft_us: r.fields.get("ttft_us").and_then(|v| v.as_u64()),
            delivery_tps: r.fields.get("delivery_tps").and_then(|v| v.as_f64()),
            prompt_tokens: r.fields.get("prompt_tokens").and_then(|v| v.as_u64()),
            generated_tokens: r.fields.get("generated_tokens").and_then(|v| v.as_u64()),
            terminal: u8::from(terminal),
            incident: u8::from(incident),
            expires_at,
            payload: serde_json::to_string(r).map_err(|_| BackendError::Encode)?,
        })
    }

    fn select(&self, q: &Query, limit: usize) -> String {
        // Hex literals keep SQL independent of client escaping and server settings.
        let mut sql = format!(
            "SELECT payload FROM {} FINAL WHERE expires_at > now()",
            self.table
        );
        match q.view {
            View::Requests => sql.push_str(" AND terminal=1"),
            View::Incidents => sql.push_str(" AND incident=1"),
            _ => {}
        }
        if q.since_us > 0 {
            write!(sql, " AND timestamp_us >= {}", q.since_us).unwrap();
        }
        if q.before_us > 0 {
            write!(sql, " AND timestamp_us < {}", q.before_us).unwrap();
        }
        for (name, value) in [
            ("component", &q.component),
            ("event", &q.event),
            ("level", &q.level),
            ("request_id", &q.request_id),
            ("model", &q.model),
            ("tier", &q.tier),
            ("stage", &q.stage),
            ("outcome", &q.outcome),
        ] {
            if !value.is_empty() {
                write!(sql, " AND {name}=unhex('").unwrap();
                for b in value.bytes() {
                    write!(sql, "{b:02x}").unwrap();
                }
                sql.push_str("')");
            }
        }
        for (key, value) in &q.filters {
            let field = keel_observability::filter_field(key);
            if key.starts_with("min_") {
                let threshold = value.parse::<u64>().expect("validated");
                write!(sql," AND JSONHas(payload,'fields','{field}') AND JSONExtractUInt(payload,'fields','{field}') >= {threshold}").unwrap();
            } else {
                let hex = value.as_bytes().iter().fold(String::new(), |mut acc, b| {
                    write!(acc, "{b:02x}").unwrap();
                    acc
                });
                let extract = if matches!(field, "surface" | "error_code" | "parser_code") {
                    "JSONExtractString"
                } else {
                    "JSONExtractRaw"
                };
                write!(
                    sql,
                    " AND {extract}(payload,'fields','{field}')=unhex('{hex}')"
                )
                .unwrap();
            }
        }
        if let Some((time, sequence, instance)) = &q.cursor {
            let op = if q.view == View::Detail { ">" } else { "<" };
            write!(
                sql,
                " AND (timestamp_us,sequence,instance) {op} ({time},{sequence},'{instance}')"
            )
            .unwrap();
        }
        let order = if q.view == View::Detail {
            "ASC"
        } else {
            "DESC"
        };
        write!(sql, " ORDER BY timestamp_us {order}, sequence {order}, instance {order}, source {order}, request_id {order}, event {order} LIMIT {} FORMAT TabSeparatedRaw", limit+1).unwrap();
        sql
    }
}

impl Backend for ClickHouse {
    fn destination(&self) -> String {
        format!("{}:{}", self.config.endpoint, self.table)
    }
    fn insert(&self, records: &[Record]) -> Result<(), BackendError> {
        if records.is_empty() {
            return Ok(());
        }
        self.initialize()?;
        let mut body = format!("INSERT INTO {} FORMAT JSONEachRow\n", self.table).into_bytes();
        for r in records {
            serde_json::to_writer(&mut body, &self.encode(r)?).map_err(|_| BackendError::Encode)?;
            body.push(b'\n');
        }
        if let Err(err) = self.post(&body, false) {
            if self.config.create_table {
                self.ready.store(false, Relaxed);
            }
            return Err(err);
        }
        Ok(())
    }
    fn query(&self, q: &Query) -> Result<Page, BackendError> {
        validate_query(q).map_err(|_| BackendError::InvalidQuery)?;
        self.initialize()?;
        let limit = if q.limit == 0 { 100 } else { q.limit };
        let data = self.post(self.select(q, limit).as_bytes(), true)?;
        let mut records = Vec::new();
        for line in data.split(|&b| b == b'\n').filter(|line| !line.is_empty()) {
            if records.len() > limit {
                return Err(BackendError::Limit);
            }
            records.push(serde_json::from_slice::<Record>(line).map_err(|_| BackendError::Decode)?);
        }
        let truncated = records.len() > limit;
        records.truncate(limit);
        Ok(Page {
            records,
            truncated,
            source: "history".into(),
        })
    }
}
