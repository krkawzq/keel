//! HTTP owns the terminal record. Other components can only contribute
//! immutable facts, including failures observed before a stream closes.
use super::{ApiError, Arc, Duration, HttpReadError, Instant, io};
use crate::{ErrorKind, delivery::Probe};
use keel_observability::{self as obs, Event};
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy)]
struct Failure {
    stage: &'static str,
    kind: &'static str,
    code: &'static str,
}

impl Failure {
    fn api(stage: &'static str, error: &ApiError) -> Self {
        let kind = error.kind.default_code();
        Self {
            stage,
            kind,
            code: known_code(&error.code).unwrap_or(kind),
        }
    }
}

// Error messages and extension-provided codes can contain user data.
fn known_code(code: &str) -> Option<&'static str> {
    macro_rules! codes {
        ($($name:literal),* $(,)?) => {
            match code { $($name => Some($name),)* _ => None }
        }
    }
    codes!(
        "model_not_found",
        "gateway_exhausted",
        "gateway_in_use",
        "gateway_session_changed",
        "gateway_registration_timeout",
        "gateway_registration_unavailable",
        "gateway_registration_failed",
        "gateway_registration_overloaded",
        "locate_preprocess_timeout",
        "locate_preprocess_unavailable",
        "locate_preprocess_failed",
        "locate_preprocess_overloaded",
        "preprocess_unavailable",
        "preprocess_failed",
        "preprocess_timeout",
        "preprocess_overloaded",
        "preprocess_panic",
        "preprocess_tier_full",
        "media_stash_full",
        "media_tier_full",
        "media_fetch_timeout",
        "media_expired",
        "unsupported_media",
        "tokenize_error",
        "router_draining",
        "router_cancel_backlog",
        "submit_job_failed",
        "submit_job_unavailable",
        "submit_job_overloaded",
        "submit_job_timeout",
        "duplicate_request_id",
        "tier_queue_full",
        "tier_queue_memory_full",
        "no_healthy_prefill_replicas",
        "no_healthy_decode_replicas",
        "unknown_tier",
        "unknown_model",
        "request_fenced",
        "request_rejected",
        "router_rejected",
        "queue_full",
        "prefill_queue_full",
        "prefill_queue_memory_full",
        "prefill_queue_timeout",
        "prefill_admission_failed",
        "prefill_dispatch_failed",
        "prefill_failed",
        "prefill_handoff_failed",
        "handoff_failed",
        "decode_queue_timeout",
        "decode_prepare_failed",
        "decode_dispatch_failed",
        "decode_failed",
        "node_draining",
        "node_unavailable",
        "replica_dead",
        "replica_error",
        "replica_unavailable",
        "stream_init_failed",
        "engine_fault",
        "kv_load_failed",
        "kv_transfer_failed",
        "kv_cache_error",
        "kv_commit_failed",
        "vision_failed",
        "vision_not_ready",
        "response_closed",
        "response_too_large",
        "upstream_stream_truncated",
        "upstream_stream_error",
        "decode_disconnected",
        "router_disconnected",
        "activation_uncertain",
        "bind_decode_target_failed",
        "decode_media_codec_error",
        "decode_media_panic",
        "engine_extra_encode",
        "handoff_relay_failed",
        "invalid_media_id",
        "invalid_media_meta",
        "invalid_media_plan",
        "invalid_media_reply",
        "invalid_task",
        "invalid_tool_sequence",
        "kv_evicted_before_decode",
        "media_decode_busy",
        "media_meta_encode",
        "media_prefill_busy",
        "media_stash_expired",
        "missing_cache_domain",
        "missing_planner",
        "native_error",
        "output_init_encode",
        "peer_dial_failed",
        "peer_dial_timeout",
        "region_import_failed",
        "replica_not_found",
        "vision_reservation",
        "vision_busy",
        "vision_too_large",
        "vision_unreachable",
    )
}

#[derive(Debug)]
pub(crate) struct Prepared {
    pub worker: String,
    pub priority: i32,
    pub prompt_tokens: u64,
    pub max_output_tokens: Option<u32>,
    pub media_count: usize,
    pub logprobs: Option<u8>,
    pub stream: bool,
}

// No lock on the token or socket path. The mux can publish the cause of
// termination independently of the task waiting for the next chunk.
#[derive(Debug, Default)]
pub(crate) struct Facts {
    pub req: OnceLock<u64>,
    pub model: OnceLock<String>,
    pub tier: OnceLock<String>,
    pub prepared: OnceLock<Prepared>,
    pub preprocess: OnceLock<Duration>,
    pub submit: OnceLock<Duration>,
    pub response_head: OnceLock<Instant>,
    pub overflow: OnceLock<Instant>,
    pub failover: OnceLock<()>,
    failure: OnceLock<Failure>,
}

#[derive(Debug, Clone)]
pub struct RequestContext {
    pub(crate) trace_id: u128,
    pub(crate) preparation: Option<Arc<crate::ingress::handoff::Preparation>>,
    facts: Option<Arc<Facts>>,
}

impl Default for RequestContext {
    fn default() -> Self {
        Self {
            trace_id: obs::new_id(),
            preparation: None,
            facts: obs::enabled().then(Arc::default),
        }
    }
}

impl RequestContext {
    pub fn request_id(&self) -> u128 {
        self.trace_id
    }

    pub(crate) fn detached() -> Self {
        Self {
            trace_id: 0,
            preparation: None,
            facts: None,
        }
    }

    pub(crate) fn facts(&self) -> Option<&Facts> {
        self.facts.as_deref()
    }

    pub(crate) fn api_error(&self, stage: &'static str, error: &ApiError) {
        if let Some(facts) = self.facts() {
            let _ = facts.failure.set(Failure::api(stage, error));
        }
    }

    pub(crate) fn mux_error(&self, code: &'static str) {
        if let Some(facts) = self.facts() {
            let _ = facts.failure.set(Failure {
                stage: "response_transport",
                kind: "upstream_error",
                code,
            });
        }
    }

    pub(crate) fn stage(&self, name: &'static str, stage: &'static str) {
        if obs::trace_progress(self.trace_id)
            && let Some(facts) = self.facts()
        {
            let mut event = Event::new("gateway", name)
                .trace(self.trace_id)
                .label("stage", stage);
            if let Some(p) = facts.prepared.get() {
                event = event
                    .num("prompt_tokens", p.prompt_tokens)
                    .text("preprocess_worker", &p.worker);
            }
            if let Some(model) = facts.model.get() {
                event = event.text("model", model);
            }
            if let Some(tier) = facts.tier.get() {
                event = event.text("tier", tier);
            }
            if let Some(&req) = facts.req.get() {
                event = event.req(req);
            }
            event.emit();
        }
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum Outcome {
    Success,
    Rejected,
    Failed,
    Cancelled,
    Abandoned,
}
impl Outcome {
    fn labels(self) -> (&'static str, &'static str) {
        match self {
            Self::Success => ("request.completed", "success"),
            Self::Rejected => ("request.rejected", "rejected"),
            Self::Failed => ("request.failed", "failed"),
            Self::Cancelled => ("request.cancelled", "cancelled"),
            Self::Abandoned => ("request.abandoned", "abandoned"),
        }
    }
}

pub(super) struct Access {
    pub context: RequestContext,
    start: Instant,
    header: Duration,
    method: &'static str,
    surface: &'static str,
    route: &'static str,
    upload: Option<Duration>,
    handler_start: Option<Instant>,
    connection_id: u64,
    request_bytes: Option<usize>,
    pub blocked: Duration,
    pub bytes: u64,
    status: Option<u16>,
    pub stream: bool,
    pub probe: Option<Probe>,
    first_frame: Option<Instant>,
    last_progress: Option<Instant>,
    failure: Option<Failure>,
    outcome: Outcome,
}

/// Trusted proxies can establish a causal link to an upstream operation.
/// A remote ID never replaces the unique ID of this HTTP exchange.
pub(super) fn traceparent(headers: &[(String, String)]) -> Option<(&str, &str)> {
    let mut matches = headers
        .iter()
        .filter(|(name, _)| name.eq_ignore_ascii_case("traceparent"));
    let (_, value) = matches.next()?;
    if matches.next().is_some() || value.len() != 55 {
        return None;
    }
    let mut parts = value.split('-');
    let (Some("00"), Some(trace), Some(span), Some(flags), None) = (
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
    ) else {
        return None;
    };
    fn hex(s: &str, len: usize) -> bool {
        s.len() == len
            && s.bytes()
                .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
    }
    if !hex(trace, 32)
        || !hex(span, 16)
        || !hex(flags, 2)
        || trace.bytes().all(|b| b == b'0')
        || span.bytes().all(|b| b == b'0')
    {
        return None;
    }
    Some((trace, span))
}

impl Access {
    pub fn start(
        start: Instant,
        connection_id: u64,
        method: &str,
        path: &str,
        parent: Option<(&str, &str)>,
        tier: Option<&str>,
    ) -> Self {
        let context = if (matches!(path, "/health" | "/ready") && matches!(method, "HEAD" | "GET"))
            || (path == "/v1/models" && method == "GET")
            || (method == "OPTIONS" && super::allowed_methods_for_path(path).is_some())
        {
            obs::count("http_probe_requests_total", 1);
            RequestContext {
                trace_id: obs::new_id(),
                preparation: None,
                facts: None,
            }
        } else {
            RequestContext::default()
        };
        let (surface, route) = match path {
            "/v1/chat/completions" => ("chat", "/v1/chat/completions"),
            "/v1/messages" => ("messages", "/v1/messages"),
            "/v1/messages/count_tokens" => ("count_tokens", "/v1/messages/count_tokens"),
            "/v1/responses" => ("responses", "/v1/responses"),
            "/v1/models" => ("models", "/v1/models"),
            "/health" => ("health", "/health"),
            "/ready" => ("ready", "/ready"),
            _ => ("unknown", "unknown"),
        };
        let method = match method {
            "GET" => "GET",
            "HEAD" => "HEAD",
            "OPTIONS" => "OPTIONS",
            "POST" => "POST",
            "DELETE" => "DELETE",
            "PATCH" => "PATCH",
            "PUT" => "PUT",
            _ => "unknown",
        };
        let header = start.elapsed();
        if let Some(facts) = context.facts() {
            let mut event = Event::new("gateway", "request.started")
                .trace(context.trace_id)
                .num("connection_id", connection_id)
                .label("method", method)
                .label("route", route)
                .label("surface", surface)
                .label(
                    "stage",
                    if path.is_empty() {
                        "http_headers"
                    } else {
                        "http_admission"
                    },
                )
                .duration("header_read_us", header);
            if let Some((trace, span)) = parent {
                event = event
                    .text("parent_trace_id", trace)
                    .text("parent_span_id", span);
            }
            if let Some(tier) = tier {
                let _ = facts.tier.set(tier.to_owned());
                event = event.text("tier", tier);
            }
            event.emit();
        }
        Self {
            start,
            connection_id,
            context,
            method,
            route,
            surface,
            header,
            upload: None,
            handler_start: None,
            request_bytes: None,
            blocked: Duration::ZERO,
            bytes: 0,
            status: None,
            stream: false,
            probe: None,
            first_frame: None,
            last_progress: None,
            failure: None,
            outcome: Outcome::Abandoned,
        }
    }

    pub fn uploaded(&mut self, start: Instant, now: Instant, size: usize) {
        self.handler_start = Some(now);
        self.upload = Some(now.saturating_duration_since(start));
        self.request_bytes = Some(size);
    }

    pub fn committed(&mut self, status: u16) {
        self.status = Some(status);
    }

    pub fn frame(&mut self, tokens: Option<u32>, failed: bool) {
        let Some(probe) = &mut self.probe else { return };
        let now = Instant::now();
        let first = probe.first().is_none();
        probe.wrote(tokens, failed, now);
        if self.bytes > 0 && self.first_frame.is_none() {
            self.first_frame = Some(now);
        }
        if self.context.facts.is_none() || !obs::trace_progress(self.context.trace_id) {
            return;
        }
        if first && probe.first().is_some()
            || self
                .last_progress
                .is_none_or(|t| now.duration_since(t) >= Duration::from_secs(1))
        {
            self.last_progress = Some(now);
            let mut event = Event::new("gateway", "gateway.output")
                .trace(self.context.trace_id)
                .label("stage", "http_delivery")
                .num("response_bytes", self.bytes)
                .duration("socket_blocked_us", self.blocked);
            event = probe.progress(event, now);
            if let Some(n) = probe.delivered() {
                event = event.num("delivered_tokens", n);
            }
            event.emit();
        }
    }

    pub fn read_error(&mut self, stage: &'static str, err: &HttpReadError) {
        let (kind, code) = match err {
            HttpReadError::Admission(_) => ("rate_limit_exceeded", "gateway_tier_full"),
            HttpReadError::BadRequest(_) => ("invalid_request", "invalid_http_request"),
            HttpReadError::NotImplemented(_) => ("invalid_request", "not_implemented"),
            HttpReadError::HeadersTooLarge => ("headers_too_large", "headers_too_large"),
            HttpReadError::PayloadTooLarge => ("payload_too_large", "payload_too_large"),
            HttpReadError::Timeout => ("timeout", "request_timeout"),
            HttpReadError::Io(e) => {
                self.io_error(stage, e);
                return;
            }
        };
        self.failure = Some(Failure { stage, kind, code });
    }

    pub fn invalid_response(&mut self) {
        self.failure = Some(Failure {
            stage: "output_encode",
            kind: "internal_error",
            code: "invalid_response_header",
        });
    }

    pub fn disconnect(&mut self, stage: &'static str) {
        self.outcome = Outcome::Cancelled;
        let stage = match (stage, self.context.facts()) {
            ("await_response", Some(f))
                if f.req.get().is_some() && f.preprocess.get().is_none() =>
            {
                "preprocess"
            }
            ("await_response", Some(f))
                if f.prepared.get().is_some() && f.submit.get().is_none() =>
            {
                "router_submit"
            }
            _ => stage,
        };
        self.failure = Some(Failure {
            stage,
            kind: "request_cancelled",
            code: "client_disconnected",
        });
    }

    pub fn io_error(&mut self, stage: &'static str, err: &io::Error) {
        use io::ErrorKind as Io;
        match err.kind() {
            Io::ConnectionAborted | Io::ConnectionReset | Io::BrokenPipe | Io::UnexpectedEof => {
                self.disconnect(stage)
            }
            kind => {
                self.outcome = Outcome::Failed;
                let (kind, code) = match kind {
                    Io::TimedOut if stage == "http_delivery" => ("timeout", "write_timeout"),
                    Io::TimedOut => ("timeout", "read_timeout"),
                    _ => ("io_error", "socket_error"),
                };
                self.failure = Some(Failure { stage, kind, code });
            }
        }
    }

    fn upstream(&self) -> Option<Failure> {
        self.context.facts()?.failure.get().copied()
    }

    pub fn truncated(&mut self) {
        self.failure = Some(self.upstream().unwrap_or(Failure {
            stage: "response_transport",
            kind: "upstream_error",
            code: "upstream_stream_truncated",
        }));
        self.outcome = Outcome::Failed;
    }

    pub(super) fn forwarded(&mut self) {
        if self.context.facts.take().is_some() {
            Event::new("gateway", "request.forwarded")
                .trace(self.context.trace_id)
                .emit();
        }
    }

    pub fn finish(&mut self) {
        let status = self.status.unwrap_or(0);
        let stream_error = self.probe.as_ref().is_some_and(Probe::failed);
        self.failure = self.failure.or_else(|| self.upstream());
        if self.failure.is_none() {
            let (stage, kind, code) = match status {
                499 => ("execution", "request_cancelled", "request_cancelled"),
                404 => ("validation", "not_found", "not_found"),
                405 => ("validation", "method_not_allowed", "method_not_allowed"),
                429 => (
                    "http_admission",
                    "rate_limit_exceeded",
                    "rate_limit_exceeded",
                ),
                400..=499 => ("validation", "invalid_request", "http_error"),
                500..=599 => (
                    "response_transport",
                    "upstream_error",
                    "upstream_http_error",
                ),
                _ if stream_error => (
                    "response_transport",
                    "upstream_error",
                    "upstream_stream_error",
                ),
                _ => {
                    self.outcome = Outcome::Success;
                    return;
                }
            };
            self.failure = Some(Failure { stage, kind, code });
        }
        let failure = self.failure.unwrap();
        self.outcome = if failure.kind == ErrorKind::Cancelled.default_code() {
            Outcome::Cancelled
        } else if !stream_error
            && ((400..500).contains(&status)
                || status == 501
                || failure.stage == "router_admission"
                || matches!(
                    failure.code,
                    "media_tier_full" | "preprocess_tier_full" | "media_stash_full"
                ))
        {
            Outcome::Rejected
        } else {
            Outcome::Failed
        };
    }

    fn summary(&self, now: Instant, facts: &Facts) -> Event {
        let (event, outcome) = self.outcome.labels();
        let mut e = Event::new("gateway", event)
            .trace(self.context.trace_id)
            .num("connection_id", self.connection_id)
            .label("method", self.method)
            .label("route", self.route)
            .label("surface", self.surface)
            .flag("stream", self.stream)
            .flag("headers_committed", self.status.is_some())
            .label("outcome", outcome)
            .duration("total_us", now.duration_since(self.start))
            .duration("header_read_us", self.header)
            .duration("socket_blocked_us", self.blocked)
            .num("response_bytes", self.bytes);
        if let Some(status) = self.status {
            e = e.num("http_status", status as u64);
        }
        if let Some(&req) = facts.req.get() {
            e = e.req(req).num("gateway_id", req >> 48);
        }
        if let Some(bytes) = self.request_bytes {
            e = e.num("request_bytes", bytes as u64);
        }
        if let Some(t) = self.upload {
            e = e.duration("body_read_us", t);
        }
        if let Some(t) = facts.preprocess.get() {
            e = e.duration("preprocess_us", *t);
        }
        if let Some(t) = facts.submit.get() {
            e = e.duration("router_submit_us", *t);
        }
        if let Some(t) = self.handler_start {
            if let Some(head) = facts.response_head.get() {
                e = e.duration("upstream_head_us", head.saturating_duration_since(t));
            }
            if let Some(first) = self.first_frame {
                e = e.duration("first_frame_us", first.saturating_duration_since(t));
            }
        }
        if let Some(start) = facts.overflow.get() {
            e = e.duration(
                "first_overflow_us",
                start.saturating_duration_since(self.start),
            );
        }
        if let Some(model) = facts.model.get() {
            e = e.text("model", model);
        }
        if let Some(tier) = facts.tier.get() {
            e = e.text("tier", tier);
        }
        if let Some(p) = facts.prepared.get() {
            if let Some(k) = p.logprobs {
                e = e.num("top_logprobs", k.into());
            }
            if let Some(max) = p.max_output_tokens {
                e = e.num("max_output_tokens", max.into());
            }
            e = e
                .num("prompt_tokens", p.prompt_tokens)
                .num("media_count", p.media_count as u64)
                .text("preprocess_worker", &p.worker)
                .flag("preprocess_failover", facts.failover.get().is_some())
                .flag("requested_stream", p.stream)
                .float("priority", p.priority.into());
        }
        if self.stream
            && let Some(probe) = &self.probe
        {
            e = probe.describe(e, now);
        }
        if let Some(f) = self.failure {
            e = e
                .label("error_stage", f.stage)
                .label("stage", f.stage)
                .label("error_code", f.code)
                .label("error_kind", f.kind);
            if f.code == "client_disconnected" {
                e = e.label("cancel_origin", "client");
            }
            if let Some(upstream) = self.upstream()
                && f.code != upstream.code
            {
                e = e.label("upstream_error_code", upstream.code);
            }
        } else {
            e = e.label(
                "stage",
                if self.outcome == Outcome::Success {
                    "http_delivery"
                } else {
                    "unknown"
                },
            );
        }
        match self.outcome {
            Outcome::Failed | Outcome::Abandoned => e.warn(),
            _ => e,
        }
    }
}

impl Drop for Access {
    fn drop(&mut self) {
        let now = Instant::now();
        if let Some(facts) = self.context.facts() {
            if self.bytes > 0 {
                obs::count("http_response_payload_bytes_total", self.bytes);
            }
            if let Some(bytes) = self.request_bytes {
                obs::count("http_request_payload_bytes_total", bytes as u64);
            }
            if self.stream {
                if let Some(tokens) = self.probe.as_ref().and_then(Probe::delivered) {
                    obs::count("generation_visible_output_tokens_total", tokens);
                }
                if self.outcome == Outcome::Failed {
                    obs::count("generation_stream_failures_total", 1);
                }
            }
            if let Some(f) = self.failure {
                match f.code {
                    "write_timeout" => obs::count("http_write_timeouts_total", 1),
                    "client_disconnected" => obs::count("http_disconnects_total", 1),
                    "response_overflow" => obs::count("http_response_overflows_total", 1),
                    _ => (),
                }
            }
            self.summary(now, facts).emit();
        }
        if let Some(probe) = self.probe.take() {
            match self.outcome {
                Outcome::Success => probe.finish(self.status.unwrap_or(200), self.stream, now),
                Outcome::Rejected => probe.incomplete(true),
                Outcome::Failed => probe.fail(),
                Outcome::Cancelled => drop(probe),
                Outcome::Abandoned => probe.incomplete(false),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trusted_parent_requires_a_single_valid_nonzero_trace_and_span() {
        let valid = "00-0123456789abcdef0123456789abcdef-0123456789abcdef-01";
        let header = |s: &str| ("TraceParent".to_string(), s.to_string());
        assert_eq!(
            traceparent(&[header(valid)]),
            Some(("0123456789abcdef0123456789abcdef", "0123456789abcdef"))
        );
        assert_eq!(traceparent(&[header(valid), header(valid)]), None);
        for invalid in [
            "00-00000000000000000000000000000000-0123456789abcdef-01",
            "00-0123456789abcdef0123456789abcdef-0000000000000000-01",
            "00-0123456789abcdef0123456789abcdef-0123456789abcdef-xx",
            "00-0123456789abcdeF0123456789abcdef-0123456789abcdef-01",
            "ff-0123456789abcdef0123456789abcdef-0123456789abcdef-01",
        ] {
            assert_eq!(traceparent(&[header(invalid)]), None);
        }
    }

    #[test]
    fn delivery_timeout_does_not_count_as_client_cancellation() {
        let metrics = crate::DeliveryMetrics::default();
        let mut access = Access::start(Instant::now(), 1, "POST", "/v1/messages", None, None);
        access.probe = Some(metrics.begin("default", Instant::now()));
        access.stream = true;
        access.committed(200);
        access.io_error("http_delivery", &io::Error::from(io::ErrorKind::TimedOut));
        assert_eq!(access.status, Some(200));
        assert_eq!(access.failure.unwrap().code, "write_timeout");
        drop(access);
        let snapshot = metrics.snapshot();
        let totals = &snapshot.groups[0].totals;
        assert_eq!((totals.failed, totals.cancelled, totals.active), (1, 0, 0));
    }

    #[test]
    fn closed_stream_keeps_mux_failure_and_rejects_extension_text() {
        let mut access = Access::start(Instant::now(), 1, "POST", "/v1/messages", None, None);
        access.context.facts = Some(Arc::default());
        access.stream = true;
        access.committed(200);
        access.context.mux_error("response_overflow");
        access.context.mux_error("upstream_stream_truncated");
        access.truncated();
        assert_eq!(access.failure.unwrap().code, "response_overflow");
        assert_eq!(access.outcome, Outcome::Failed);
        let unsafe_error = ApiError::internal("arbitrary_private_input", "private message");
        let failure = Failure::api("preprocess", &unsafe_error);
        assert_eq!(failure.code, "internal_error");
    }
}
