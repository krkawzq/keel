//! Optional generation entrypoint using model and routing headers.
use crate::{
    ApiError, BoxFuture, GatewayHandler, GatewayResponse, GenerationPipeline, GenerationRoute,
    HttpApiRequest, LocalPreprocessPolicy, PreprocessClient, ReqIdGenerator, ResponseStreamMux,
    RouterBridge, WorkerTarget, error_response,
};
use keel_router::{BillSalt, BillingIdentity, TierId};
use std::{sync::Arc, time::Duration};
/// Timeouts for new router and preprocessing calls from a managed gateway.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GatewayTimeouts {
    pub router_ms: u32,
    pub preprocess_ms: u32,
    pub worker_cache_ms: u32,
}
impl Default for GatewayTimeouts {
    fn default() -> Self {
        Self {
            router_ms: 30_000,
            preprocess_ms: 30_000,
            worker_cache_ms: 5000,
        }
    }
}

pub type LiveTimeouts = Arc<parking_lot::RwLock<GatewayTimeouts>>;

/// Configuration for [`GenerationGatewayHandler`].
#[derive(Debug, Clone)]
pub struct GenerationGatewayConfig {
    pub model_ids: Vec<String>,
    pub default_tier: TierId,
    pub tier_header: String,
    pub priority_header: String,
    pub tenant_header: String,
    pub bill_salt_header: String,
}

impl Default for GenerationGatewayConfig {
    fn default() -> Self {
        Self {
            model_ids: Vec::new(),
            default_tier: TierId::new("default"),
            tier_header: "x-keel-tier".into(),
            priority_header: "x-keel-priority".into(),
            tenant_header: "x-keel-tenant".into(),
            bill_salt_header: "x-keel-bill-salt".into(),
        }
    }
}

impl GenerationGatewayConfig {
    pub fn new(model_ids: Vec<String>, default_tier: TierId) -> Self {
        Self {
            model_ids,
            default_tier,
            ..Self::default()
        }
    }
}

/// Applies configured routing headers and model selection before handing off to the gateway.
pub struct GenerationGatewayHandler {
    config: GenerationGatewayConfig,
    pipeline: GenerationPipeline,
    delivery: crate::DeliveryMetrics,
    live_tier: Option<Arc<parking_lot::RwLock<TierId>>>,
}

impl GenerationGatewayHandler {
    pub fn new(
        config: GenerationGatewayConfig,
        req_ids: Arc<ReqIdGenerator>,
        preprocess: Arc<PreprocessClient>,
        router: RouterBridge,
        mux: ResponseStreamMux,
    ) -> Self {
        Self {
            config,
            delivery: Default::default(),
            live_tier: None,
            pipeline: GenerationPipeline::new(req_ids, preprocess, router, mux),
        }
    }

    pub fn from_router(
        config: GenerationGatewayConfig,
        req_ids: Arc<ReqIdGenerator>,
        router: RouterBridge,
    ) -> Self {
        Self {
            config,
            delivery: Default::default(),
            live_tier: None,
            pipeline: GenerationPipeline::from_router(req_ids, router),
        }
    }

    pub fn with_preprocess_timeout(mut self, timeout: Duration) -> Self {
        self.pipeline = self.pipeline.with_preprocess_timeout(timeout);
        self
    }

    pub fn with_fixed_worker(mut self, target: WorkerTarget) -> Self {
        self.pipeline = self.pipeline.with_fixed_worker(target);
        self
    }

    pub fn with_local_preprocess_policy(mut self, policy: LocalPreprocessPolicy) -> Self {
        self.pipeline = self.pipeline.with_local_preprocess_policy(policy);
        self
    }

    pub fn with_live_tier(mut self, tier: Arc<parking_lot::RwLock<TierId>>) -> Self {
        self.live_tier = Some(tier);
        self
    }

    pub fn with_delivery_metrics(mut self, metrics: crate::DeliveryMetrics) -> Self {
        self.delivery = metrics;
        self
    }

    pub fn delivery_metrics(&self) -> &crate::DeliveryMetrics {
        &self.delivery
    }

    fn route_tier<'a>(&'a self, headers: &'a [(String, String)]) -> &'a str {
        find_header(headers, &self.config.tier_header)
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| self.config.default_tier.as_str())
    }

    pub fn config(&self) -> &GenerationGatewayConfig {
        &self.config
    }

    pub fn req_ids(&self) -> &Arc<ReqIdGenerator> {
        self.pipeline.req_ids()
    }

    pub fn preprocess(&self) -> &Arc<PreprocessClient> {
        self.pipeline.preprocess()
    }

    pub fn router(&self) -> &RouterBridge {
        self.pipeline.router()
    }

    pub fn router_bridge(&self) -> &Arc<RouterBridge> {
        self.pipeline.router_bridge()
    }

    pub fn mux(&self) -> &ResponseStreamMux {
        self.pipeline.mux()
    }
}

impl GatewayHandler for GenerationGatewayHandler {
    fn handoff(&self) -> Option<crate::GatewayHandoff> {
        Some(self.router().handoff())
    }

    fn prepare_headers(&self, headers: &mut Vec<(String, String)>) {
        if let Some(tier) = &self.live_tier {
            let tier = tier.read();
            if *tier == self.config.default_tier {
                return;
            }
            if let Some((_, value)) = headers
                .iter_mut()
                .find(|(key, _)| key.eq_ignore_ascii_case(&self.config.tier_header))
            {
                if value.trim().is_empty() {
                    *value = tier.as_str().to_owned();
                }
            } else {
                headers.push((self.config.tier_header.clone(), tier.as_str().to_owned()));
            }
        }
    }

    fn admission_tier<'a>(&'a self, headers: &'a [(String, String)]) -> &'a str {
        self.route_tier(headers)
    }

    fn observed_tier<'a>(&'a self, headers: &'a [(String, String)]) -> Option<&'a str> {
        let tier = self.route_tier(headers);
        (tier == self.config.default_tier.as_str() || self.delivery.configured_tier(tier))
            .then_some(tier)
    }

    fn delivery_group<'a>(
        &'a self,
        headers: &'a [(String, String)],
    ) -> Option<(&'a crate::DeliveryMetrics, &'a str)> {
        Some((&self.delivery, self.route_tier(headers)))
    }

    fn models(&self) -> Vec<String> {
        self.config.model_ids.clone()
    }

    fn handle<'a>(&'a self, req: HttpApiRequest) -> BoxFuture<'a, GatewayResponse> {
        Box::pin(async move {
            let tier = TierId::new(self.route_tier(&req.headers));
            let priority = find_header(&req.headers, &self.config.priority_header)
                .and_then(|v| v.trim().parse::<i32>().ok())
                .unwrap_or(0);
            let tenant = find_header(&req.headers, &self.config.tenant_header)
                .map(|v| v.trim().as_bytes().to_vec())
                .unwrap_or_default();
            let billing = billing_identity(&req.headers, &self.config.bill_salt_header);

            let requested_model = extract_model_hint(&req.body);
            if !self.config.model_ids.is_empty()
                && let Some(ref requested) = requested_model
                && !self.config.model_ids.iter().any(|id| id == requested)
            {
                let err = ApiError::not_found(
                    "model_not_found",
                    format!("model '{requested}' is not served by this gateway"),
                )
                .with_param("model");
                req.context.api_error("validation", &err);
                return error_response(req.surface, &err);
            }
            let model_hint = requested_model.or_else(|| self.config.model_ids.first().cloned());
            if let Some(facts) = req.context.facts()
                && !self.config.model_ids.is_empty()
                && let Some(model) = &model_hint
            {
                let _ = facts.model.set(model.clone());
            }
            let has_media_hint = body_has_media_hint(&req.body);

            self.pipeline
                .dispatch(
                    req,
                    GenerationRoute {
                        tier,
                        priority,
                        tenant,
                        billing,
                        model_hint,
                        has_media_hint,
                        affinity_key: None,
                    },
                )
                .await
        })
    }
}

fn find_header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    if name.is_empty() {
        return None;
    }
    headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(name))
        .map(|(_, v)| v.as_str())
}

fn billing_identity(headers: &[(String, String)], name: &str) -> BillingIdentity {
    let mut values = headers
        .iter()
        .filter(|(key, _)| !name.is_empty() && key.eq_ignore_ascii_case(name));
    let Some((_, value)) = values.next() else {
        return BillingIdentity::Missing;
    };
    match (parse_bill_salt(value), values.next()) {
        (Some(salt), None) => BillingIdentity::Explicit(salt),
        _ => BillingIdentity::Invalid,
    }
}

fn parse_bill_salt(raw: &str) -> Option<BillSalt> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        return u128::from_str_radix(hex, 16).ok().map(BillSalt);
    }
    if trimmed.len() == 32 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return u128::from_str_radix(trimmed, 16).ok().map(BillSalt);
    }
    trimmed.parse::<u128>().ok().map(BillSalt)
}

/// Scans the top-level JSON object for a `"model": "<id>"` string field without deserializing
/// large multimodal payloads on the Gateway event loop, skipping nested objects, arrays, and
/// string literals so nested `"model"` occurrences inside messages are ignored.
pub fn extract_model_hint(body: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(body).ok()?;
    let text = text.strip_prefix('\u{FEFF}').unwrap_or(text);
    let bytes = text.as_bytes();
    let mut i = skip_ws(bytes, 0);
    if bytes.get(i) != Some(&b'{') {
        return None;
    }
    i += 1;
    loop {
        i = skip_ws(bytes, i);
        match bytes.get(i)? {
            b'}' => return None,
            b'"' => {}
            _ => return None,
        }
        let (key_start, key_end, next_i) = scan_json_string(bytes, i)?;
        let key = bytes.get(key_start..key_end)?;
        let is_model_key = if !key.contains(&b'\\') {
            key == b"model"
        } else {
            serde_json::from_str::<String>(text.get(i..next_i)?)
                .ok()
                .as_deref()
                == Some("model")
        };
        i = skip_ws(bytes, next_i);
        if bytes.get(i) != Some(&b':') {
            return None;
        }
        i = skip_ws(bytes, i + 1);
        if is_model_key && bytes.get(i) == Some(&b'"') {
            let (val_start, val_end, val_next) = scan_json_string(bytes, i)?;
            let value = if !bytes.get(val_start..val_end)?.contains(&b'\\') {
                text.get(val_start..val_end)?.to_owned()
            } else {
                serde_json::from_str::<String>(text.get(i..val_next)?).ok()?
            };
            if !value.is_empty() {
                return Some(value);
            }
            i = val_next;
        } else {
            i = skip_json_value(bytes, i)?;
        }
        i = skip_ws(bytes, i);
        match bytes.get(i) {
            Some(&b',') => i += 1,
            Some(&b'}') => return None,
            _ => return None,
        }
    }
}

fn skip_ws(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

fn scan_json_string(bytes: &[u8], start: usize) -> Option<(usize, usize, usize)> {
    if bytes.get(start) != Some(&b'"') {
        return None;
    }
    let mut i = start + 1;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => {
                if i + 1 >= bytes.len() {
                    return None;
                }
                i += 2;
            }
            b'"' => return Some((start + 1, i, i + 1)),
            0..=0x1f => return None,
            _ => i += 1,
        }
    }
    None
}

fn skip_json_value(bytes: &[u8], start: usize) -> Option<usize> {
    let &first = bytes.get(start)?;
    match first {
        b'"' => scan_json_string(bytes, start).map(|(_, _, next)| next),
        b'{' | b'[' => {
            let mut depth = 1usize;
            let mut i = start + 1;
            while i < bytes.len() {
                match bytes[i] {
                    b'"' => {
                        let (_, _, next) = scan_json_string(bytes, i)?;
                        i = next;
                    }
                    b'{' | b'[' => {
                        depth += 1;
                        i += 1;
                    }
                    b'}' | b']' => {
                        depth -= 1;
                        i += 1;
                        if depth == 0 {
                            return Some(i);
                        }
                    }
                    _ => i += 1,
                }
            }
            None
        }
        _ => {
            let mut i = start;
            while i < bytes.len() {
                match bytes[i] {
                    b',' | b'}' | b']' => break,
                    b if b.is_ascii_whitespace() => break,
                    _ => i += 1,
                }
            }
            (i > start).then_some(i)
        }
    }
}

/// Cheap substring hint indicating whether the request body likely carries image media.
fn body_has_media_hint(body: &[u8]) -> bool {
    const MARKERS: [&[u8]; 5] = [
        b"\"image_url\"",
        b"\"input_image\"",
        b"\"data:image/",
        b"\"type\":\"image\"",
        b"\"type\": \"image\"",
    ];
    MARKERS.iter().any(|m| find_subslice(body, m).is_some())
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn model_hint_keeps_utf8_boundaries_and_rejects_broken_strings() {
        let valid = r#"{"\u006dodel":"多语🌐"}"#;
        assert_eq!(
            extract_model_hint(valid.as_bytes()).as_deref(),
            Some("多语🌐")
        );
        for end in 0..valid.len() - 2 {
            assert!(extract_model_hint(&valid.as_bytes()[..end]).is_none());
        }
        assert!(extract_model_hint(b"{\"model\":\"a\nb\"}").is_none());
    }

    #[test]
    fn extract_model_hint_ignores_nested_model_fields_and_strings() {
        let payload = br#"{
            "messages": [
                {"role": "user", "content": "please ignore \"model\": \"fake-in-string\""},
                {"role": "assistant", "model": "fake-in-array-object", "content": "ok"}
            ],
            "metadata": {"model": "fake-in-nested-object", "brace": "}"},
            "model": "demo-model-real"
        }"#;
        assert_eq!(
            extract_model_hint(payload).as_deref(),
            Some("demo-model-real")
        );

        let only_nested = br#"{
            "messages": [{"role": "user", "content": "{\"model\": \"fake\"}"}],
            "nested": {"model": "fake-nested"}
        }"#;
        assert_eq!(extract_model_hint(only_nested), None);

        let escaped = br#"{"metadata": {"k": "v"}, "model": "org\/demo-model"}"#;
        assert_eq!(
            extract_model_hint(escaped).as_deref(),
            Some("org/demo-model")
        );

        let with_bom = "\u{FEFF}{\"model\": \"bom-model\"}";
        assert_eq!(
            extract_model_hint(with_bom.as_bytes()).as_deref(),
            Some("bom-model")
        );
    }

    #[test]
    fn malformed_or_duplicate_identity_is_distinct_from_absence() {
        let name = "X-Keel-Bill-Salt";
        assert_eq!(billing_identity(&[], name), BillingIdentity::Missing);
        assert_eq!(
            billing_identity(&[(name.into(), "bad".into())], name),
            BillingIdentity::Invalid
        );
        let duplicate = [(name.into(), "7".into()), (name.to_lowercase(), "8".into())];
        assert_eq!(billing_identity(&duplicate, name), BillingIdentity::Invalid);
        assert_eq!(
            billing_identity(&duplicate[..1], name),
            BillingIdentity::Explicit(BillSalt(7))
        );
    }

    #[test]
    fn parse_bill_salt_supports_hex_and_decimal() {
        assert_eq!(
            parse_bill_salt("000000000000000000000000000000ff"),
            Some(BillSalt(0xff))
        );
        assert_eq!(parse_bill_salt("0x1234abcd"), Some(BillSalt(0x1234_abcd)));
        assert_eq!(parse_bill_salt("9876543210"), Some(BillSalt(9_876_543_210)));
        assert_eq!(parse_bill_salt("  "), None);
        assert_eq!(parse_bill_salt("not-valid"), None);
    }
}
