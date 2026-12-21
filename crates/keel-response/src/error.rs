//! Canonical error-to-wire formatting across OpenAI and Anthropic surfaces.

use keel_protocol::{ApiError, ErrorKind, Surface};
use keel_render::OutputError;
use serde_json::{Value, json};

use crate::types::{sse_data, sse_event};

/// Maps a canonical [`ErrorKind`] to the OpenAI `"error.type"` string.
pub const fn openai_error_type(kind: ErrorKind) -> &'static str {
    match kind {
        ErrorKind::InvalidRequest
        | ErrorKind::ContextLengthExceeded
        | ErrorKind::MethodNotAllowed
        | ErrorKind::PayloadTooLarge
        | ErrorKind::HeadersTooLarge => "invalid_request_error",
        ErrorKind::Authentication => "authentication_error",
        ErrorKind::PermissionDenied => "permission_error",
        ErrorKind::NotFound => "not_found_error",
        ErrorKind::RateLimited => "rate_limit_error",
        ErrorKind::Overloaded
        | ErrorKind::ServiceUnavailable
        | ErrorKind::UpstreamError
        | ErrorKind::Timeout
        | ErrorKind::Cancelled
        | ErrorKind::Internal => "server_error",
    }
}

/// Maps a canonical [`ErrorKind`] to the Anthropic `"error.type"` string.
pub const fn anthropic_error_type(kind: ErrorKind) -> &'static str {
    match kind {
        ErrorKind::InvalidRequest
        | ErrorKind::ContextLengthExceeded
        | ErrorKind::MethodNotAllowed
        | ErrorKind::HeadersTooLarge => "invalid_request_error",
        ErrorKind::PayloadTooLarge => "request_too_large",
        ErrorKind::Authentication => "authentication_error",
        ErrorKind::PermissionDenied => "permission_error",
        ErrorKind::NotFound => "not_found_error",
        ErrorKind::RateLimited => "rate_limit_error",
        ErrorKind::Overloaded | ErrorKind::ServiceUnavailable => "overloaded_error",
        ErrorKind::UpstreamError
        | ErrorKind::Timeout
        | ErrorKind::Cancelled
        | ErrorKind::Internal => "api_error",
    }
}

/// Converts a model output parser [`OutputError`] into a structured [`ApiError`].
pub fn output_error_to_api(err: &OutputError) -> ApiError {
    let code = if err.internal {
        err.code
    } else if err.code.is_empty() {
        "model_output_error"
    } else {
        err.code
    };
    ApiError::new(ErrorKind::Internal, code, err.message)
}

pub(crate) fn error_body_value(surface: Surface, err: &ApiError) -> Value {
    match surface {
        Surface::Messages | Surface::CountTokens => json!({
            "type": "error",
            "error": {
                "type": anthropic_error_type(err.kind),
                "message": err.message
            }
        }),
        Surface::Chat | Surface::Responses => json!({
            "error": {
                "message": err.message,
                "type": openai_error_type(err.kind),
                "param": err.param,
                "code": err.code
            }
        }),
    }
}

/// Encodes an [`ApiError`] as an HTTP `(status_code, application/json body)` pair matching the
/// requested protocol [`Surface`].
pub fn encode_error_json(surface: Surface, err: &ApiError) -> (u16, Vec<u8>) {
    let body = error_body_value(surface, err);
    (
        err.http_status(),
        serde_json::to_vec(&body).unwrap_or_default(),
    )
}

/// Encodes a standalone mid-stream SSE error event for when streaming has already started
/// (e.g. a downstream node crash detected by Gateway or an already-opened Chat/Anthropic stream).
pub fn encode_error_sse(surface: Surface, err: &ApiError) -> Vec<u8> {
    match surface {
        Surface::Chat => {
            let mut buf = sse_data(&error_body_value(Surface::Chat, err));
            buf.extend_from_slice(b"data: [DONE]\n\n");
            buf
        }
        Surface::Messages | Surface::CountTokens => {
            sse_event("error", &error_body_value(Surface::Messages, err))
        }
        Surface::Responses => sse_event(
            "error",
            &json!({
                "type": "error",
                "code": err.code,
                "message": err.message,
                "param": err.param,
                "sequence_number": 0
            }),
        ),
    }
}
