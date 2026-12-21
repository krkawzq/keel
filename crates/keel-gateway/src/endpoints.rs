//! Gateway-owned non-generation HTTP endpoint formatters (`/health`, `/v1/models`,
//! `/v1/messages/count_tokens`) and error response assembly helpers.

use keel_link::RejectReason;
use keel_protocol::{ApiError, Surface};
use keel_response::{CONTENT_TYPE_JSON, encode_error_json};
use serde_json::{Value, json};

use crate::http::GatewayResponse;

pub fn encode_health() -> Vec<u8> {
    br#"{"status":"ok"}"#.to_vec()
}

pub fn encode_count_tokens(input_tokens: u32) -> Vec<u8> {
    serde_json::to_vec(&json!({ "input_tokens": input_tokens })).unwrap_or_default()
}

pub fn encode_models(model_ids: &[String]) -> Vec<u8> {
    let data: Vec<Value> = model_ids
        .iter()
        .map(|id| {
            json!({
                "id": id,
                "object": "model",
                "created": 0,
                "owned_by": "system"
            })
        })
        .collect();
    serde_json::to_vec(&json!({ "object": "list", "data": data })).unwrap_or_default()
}

/// Builds an immediate HTTP JSON error [`GatewayResponse`] formatted for `surface`.
pub fn error_response(surface: Surface, err: &ApiError) -> GatewayResponse {
    let (status, body) = encode_error_json(surface, err);
    GatewayResponse::Immediate {
        status,
        content_type: CONTENT_TYPE_JSON.into(),
        body,
    }
}

/// Maps a `keel-link` RPC/transport failure into a structured [`ApiError`].
pub fn link_error_to_api(op: &str, err: keel_link::Error) -> ApiError {
    match err {
        keel_link::Error::Timeout => {
            ApiError::timeout(format!("{op}_timeout"), format!("{op} timed out"))
        }
        keel_link::Error::Cancelled => ApiError::cancelled(format!("{op} was cancelled")),
        keel_link::Error::Full | keel_link::Error::Rejected(RejectReason::Busy) => {
            ApiError::overloaded(format!("{op}_overloaded"), format!("{op}: {err}"))
        }
        keel_link::Error::NoRoute
        | keel_link::Error::NoEndpoint
        | keel_link::Error::PeerLost
        | keel_link::Error::Closed
        | keel_link::Error::Aborted
        | keel_link::Error::Rejected(RejectReason::Dropped) => {
            ApiError::unavailable(format!("{op}_unavailable"), format!("{op}: {err}"))
        }
        keel_link::Error::TooLarge => ApiError::payload_too_large(format!("{op}: {err}")),
        other => ApiError::upstream(format!("{op}_failed"), format!("{op}: {other}")),
    }
}
