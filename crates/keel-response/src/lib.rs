//! Pure, IO-free response encoding components for OpenAI Chat Completions,
//! OpenAI Responses, and Anthropic Messages.
//!
//! `keel-response` owns generation response formatting (both SSE streaming and buffered JSON)
//! and canonical `ApiError` wire formatting across surfaces. HTTP server endpoints such as
//! `/health`, `/v1/models`, and `/v1/messages/count_tokens` are assembled by `keel-gateway`.

pub mod anthropic;
pub mod chat;
pub mod encoder;
pub mod error;
pub mod handover;
pub use handover::OutputCheckpoint;
pub mod responses;
pub mod types;

pub use encoder::ResponseEncoder;
pub use error::{
    anthropic_error_type, encode_error_json, encode_error_sse, openai_error_type,
    output_error_to_api,
};
pub use keel_protocol::{ApiError, ErrorKind};
pub use types::{
    CONTENT_TYPE_JSON, CONTENT_TYPE_SSE, PromptUsage, ResponseFrame, ResponseHeadMeta,
    ResponseTarget,
};
