//! Opt-in application metadata on a successful SSE stream.
//! The transport owns the response framing, output accounting and keepalives.
use super::{is_http_token_byte, is_valid_header_value};
use keel_protocol::{ApiError, Surface};
use keel_router::EncodedChunk;
use std::fmt::{Display, Write};
use std::io;

/// Shared by all connections of a listener. Consume private request headers
/// before the gateway forwards the remaining headers to the application.
/// Return a fresh formatter per negotiated stream. A rejection stops API
/// dispatch before the gateway accepts the request body.
pub trait SseExtension: Send + Sync + 'static {
    /// Non-API routes have no surface. Their normal status takes precedence
    /// over negotiation errors, as do OPTIONS and disallowed methods.
    fn negotiate(
        &self,
        surface: Option<Surface>,
        headers: &mut Vec<(String, String)>,
    ) -> Result<Option<SseMetadata>, ApiError>;
}

type Formatter = dyn FnMut(&EncodedChunk, &mut SseFields) -> io::Result<()> + Send;

/// Metadata owned by one request. The formatter runs once for each nonempty
/// encoded chunk. The gateway inserts its fields before each data line in
/// that chunk and reuses the rendered bytes on short writes.
pub struct SseMetadata {
    headers: String,
    fields: SseFields,
    format: Box<Formatter>,
}

impl SseMetadata {
    pub fn new(
        format: impl FnMut(&EncodedChunk, &mut SseFields) -> io::Result<()> + Send + 'static,
    ) -> Self {
        Self {
            headers: String::new(),
            fields: SseFields(String::with_capacity(48)),
            format: Box::new(format),
        }
    }

    /// Acknowledge a negotiated extension in an application response header.
    /// Framing, CORS and request identity stay under gateway control.
    pub fn with_header(mut self, name: &str, value: &str) -> Result<Self, ApiError> {
        if name.len() <= 2
            || !name.as_bytes()[..2].eq_ignore_ascii_case(b"x-")
            || !name.bytes().all(is_http_token_byte)
            || name.eq_ignore_ascii_case("x-request-id")
            || !is_valid_header_value(value)
        {
            return Err(ApiError::internal(
                "invalid_response_header",
                "Invalid SSE extension header",
            ));
        }
        self.headers.push_str(name);
        self.headers.push_str(": ");
        self.headers.push_str(value);
        self.headers.push_str("\r\n");
        Ok(self)
    }

    pub fn headers(&self) -> &str {
        &self.headers
    }

    /// Negotiated metadata requires complete LF or CRLF terminated lines
    /// so a provider cannot split the data field name across chunks.
    /// Render into the reusable stream buffer. Errors after response
    /// commitment truncate the stream and cancel upstream work.
    pub fn render(&mut self, chunk: &EncodedChunk) -> io::Result<&[u8]> {
        if !chunk.payload.is_empty() && !chunk.payload.ends_with(b"\n") {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "incomplete SSE metadata line",
            ));
        }
        self.fields.0.clear();
        (self.format)(chunk, &mut self.fields)?;
        Ok(self.fields.0.as_bytes())
    }
}

/// Additional SSE fields. Standard SSE fields belong to the response encoder.
pub struct SseFields(String);

impl SseFields {
    pub fn push(&mut self, name: &str, value: impl Display) -> io::Result<()> {
        let invalid = || io::Error::new(io::ErrorKind::InvalidInput, "invalid SSE extension field");
        if name.is_empty()
            || !name.bytes().all(is_http_token_byte)
            || matches!(name, "data" | "event" | "id" | "retry")
        {
            return Err(invalid());
        }
        let start = self.0.len();
        self.0.push_str(name);
        self.0.push_str(": ");
        let value_start = self.0.len();
        if write!(self.0, "{value}").is_err() || self.0[value_start..].contains(['\r', '\n']) {
            self.0.truncate(start);
            return Err(invalid());
        }
        self.0.push('\n');
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_rejects_split_lines_before_counting_them() {
        let mut meta = SseMetadata::new(|chunk, fields| fields.push("x-n", chunk.generated_tokens));
        let mut chunk = EncodedChunk {
            seq: 0,
            payload: b"da".to_vec(),
            output_tokens: None,
            generated_tokens: 1,
            failed: false,
            is_final: false,
        };
        assert!(meta.render(&chunk).is_err());
        chunk.payload = b"data: first\r\n".to_vec();
        assert_eq!(meta.render(&chunk).unwrap(), b"x-n: 1\n");
    }

    #[test]
    fn metadata_preserves_http_and_event_framing() {
        for (name, value) in [
            ("Content-Length", "0"),
            ("X-Request-Id", "id"),
            ("X-:test", "id"),
            ("X-Test", "value\r\nConnection: close"),
        ] {
            assert!(
                SseMetadata::new(|_, _| Ok(()))
                    .with_header(name, value)
                    .is_err()
            );
        }
        let mut fields = SseFields(String::new());
        fields.push("offset", 19).unwrap();
        assert!(fields.push("event", "control").is_err());
        assert!(fields.push("offset", "0\ndata: injected").is_err());
        fields.push("phase", "decode").unwrap();
        assert_eq!(fields.0, "offset: 19\nphase: decode\n");
    }
}
