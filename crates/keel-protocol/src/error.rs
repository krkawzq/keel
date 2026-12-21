//! Unified external API error taxonomy shared across protocol, response, router, gateway,
//! node, and model layers.

use serde::{Deserialize, Serialize};

/// Canonical error class mapping internal failures to standard HTTP status codes and
/// surface-specific wire error types (OpenAI / Anthropic).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    InvalidRequest,
    ContextLengthExceeded,
    Authentication,
    PermissionDenied,
    NotFound,
    MethodNotAllowed,
    PayloadTooLarge,
    HeadersTooLarge,
    RateLimited,
    Overloaded,
    ServiceUnavailable,
    UpstreamError,
    Timeout,
    Cancelled,
    Internal,
}

impl ErrorKind {
    /// Standard HTTP status code for this error class across all API surfaces.
    pub const fn http_status(self) -> u16 {
        match self {
            Self::InvalidRequest | Self::ContextLengthExceeded => 400,
            Self::Authentication => 401,
            Self::PermissionDenied => 403,
            Self::NotFound => 404,
            Self::MethodNotAllowed => 405,
            Self::PayloadTooLarge => 413,
            Self::RateLimited => 429,
            Self::HeadersTooLarge => 431,
            Self::Cancelled => 499,
            Self::Internal => 500,
            Self::UpstreamError => 502,
            Self::Overloaded | Self::ServiceUnavailable => 503,
            Self::Timeout => 504,
        }
    }

    /// Default machine-readable error code when a more specific code is not provided.
    pub const fn default_code(self) -> &'static str {
        match self {
            Self::InvalidRequest => "invalid_request",
            Self::ContextLengthExceeded => "context_length_exceeded",
            Self::Authentication => "authentication_error",
            Self::PermissionDenied => "permission_denied",
            Self::NotFound => "not_found",
            Self::MethodNotAllowed => "method_not_allowed",
            Self::PayloadTooLarge => "payload_too_large",
            Self::HeadersTooLarge => "headers_too_large",
            Self::RateLimited => "rate_limit_exceeded",
            Self::Overloaded => "overloaded",
            Self::ServiceUnavailable => "service_unavailable",
            Self::UpstreamError => "upstream_error",
            Self::Timeout => "timeout",
            Self::Cancelled => "request_cancelled",
            Self::Internal => "internal_error",
        }
    }
}

/// Structured, serializable external API error propagated from preprocessing, scheduling,
/// and inference execution back to HTTP/SSE response encoders.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
#[error("{code}: {message}")]
pub struct ApiError {
    pub kind: ErrorKind,
    pub code: String,
    pub message: String,
    #[serde(default)]
    pub param: Option<String>,
}

impl ApiError {
    pub fn new(kind: ErrorKind, code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            kind,
            code: code.into(),
            message: message.into(),
            param: None,
        }
    }

    pub fn with_param(mut self, param: impl Into<String>) -> Self {
        self.param = Some(param.into());
        self
    }

    pub fn with_optional_param(mut self, param: Option<String>) -> Self {
        self.param = param;
        self
    }

    pub const fn http_status(&self) -> u16 {
        self.kind.http_status()
    }

    pub fn bad_request(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(ErrorKind::InvalidRequest, code, message)
    }

    pub fn context_length_exceeded(message: impl Into<String>) -> Self {
        Self::new(
            ErrorKind::ContextLengthExceeded,
            "context_length_exceeded",
            message,
        )
        .with_param("messages")
    }

    pub fn not_found(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(ErrorKind::NotFound, code, message)
    }

    pub fn method_not_allowed(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::MethodNotAllowed, "method_not_allowed", message)
    }

    pub fn payload_too_large(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::PayloadTooLarge, "payload_too_large", message)
    }

    pub fn headers_too_large(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::HeadersTooLarge, "headers_too_large", message)
    }

    pub fn rate_limited(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(ErrorKind::RateLimited, code, message)
    }

    pub fn overloaded(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Overloaded, code, message)
    }

    pub fn unavailable(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(ErrorKind::ServiceUnavailable, code, message)
    }

    pub fn upstream(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(ErrorKind::UpstreamError, code, message)
    }

    pub fn timeout(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Timeout, code, message)
    }

    pub fn cancelled(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Cancelled, "request_cancelled", message)
    }

    pub fn internal(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Internal, code, message)
    }
}

impl From<crate::Error> for ApiError {
    fn from(err: crate::Error) -> Self {
        match err {
            crate::Error::TooLarge(_) => Self::payload_too_large(err.to_string()),
            crate::Error::InvalidBody => Self::bad_request("invalid_body", err.to_string()),
            crate::Error::InvalidJson { .. } => Self::bad_request("invalid_json", err.to_string()),
            crate::Error::NoMessages => {
                Self::bad_request("no_messages", err.to_string()).with_param("messages")
            }
        }
    }
}
