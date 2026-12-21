//! Output pacing for deployments behind a delegated relay.
use keel_gateway::{SseExtension, SseMetadata};
use keel_protocol::{ApiError, Surface};
use std::io::{self, Read};

/// Install this adapter even without a configured key to reject delegated
/// requests and consume private headers before they reach the model.
#[derive(Default)]
pub struct OutputPacing {
    key: Option<Vec<u8>>,
}

impl OutputPacing {
    pub fn from_env() -> io::Result<Self> {
        let Some(path) = std::env::var_os("KEEL_OUTPUT_PACING_KEY_FILE") else {
            return Ok(Self::default());
        };
        let mut key = Vec::new();
        std::fs::File::open(path)?
            .take(4097)
            .read_to_end(&mut key)?;
        Self::new(key)
    }

    pub fn new(mut key: Vec<u8>) -> io::Result<Self> {
        let bounded = key.len() <= 4096;
        while matches!(key.last(), Some(b'\r' | b'\n')) {
            key.pop();
        }
        if !bounded || key.len() < 32 || !key.iter().all(u8::is_ascii_graphic) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid output pacing key",
            ));
        }
        Ok(Self { key: Some(key) })
    }
}

impl SseExtension for OutputPacing {
    fn negotiate(
        &self,
        surface: Option<Surface>,
        headers: &mut Vec<(String, String)>,
    ) -> Result<Option<SseMetadata>, ApiError> {
        let mut version = None;
        let mut authenticated = None;
        let mut duplicate = false;
        headers.retain(|(name, value)| {
            if name.eq_ignore_ascii_case("x-keel-output-pacing") {
                duplicate |= version.replace(value == "v1").is_some();
            } else if name.eq_ignore_ascii_case("x-keel-output-pacing-key") {
                let valid = self
                    .key
                    .as_deref()
                    .is_some_and(|key| constant_time_eq::constant_time_eq(value.as_bytes(), key));
                duplicate |= authenticated.replace(valid).is_some();
            } else {
                return !name.eq_ignore_ascii_case("x-output-pacing");
            }
            false
        });

        match (version, authenticated, duplicate) {
            (None, None, false) => Ok(None),
            (Some(true), Some(true), false)
                if matches!(surface, Some(Surface::Chat | Surface::Responses)) =>
            {
                let mut generated = 0;
                SseMetadata::new(move |chunk, fields| {
                    generated = generated.max(chunk.generated_tokens.min(i32::MAX as u32));
                    fields.push("keel-output-tokens", generated)
                })
                .with_header("X-Keel-Output-Pacing", "v1")
                .map(Some)
            }
            _ => Err(ApiError::unavailable(
                "output_pacing_unavailable",
                "Output pacing unavailable",
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_router::EncodedChunk;

    fn request() -> Vec<(String, String)> {
        vec![
            ("X-Keel-Output-Pacing".into(), "v1".into()),
            ("X-Keel-Output-Pacing-Key".into(), "k".repeat(32)),
            ("X-Output-Pacing".into(), "on".into()),
            ("x-request-id".into(), "id".into()),
        ]
    }

    #[test]
    fn delegated_streams_keep_independent_monotonic_counts() {
        let adapter = OutputPacing::new(format!("{}\r\n", "k".repeat(32)).into_bytes()).unwrap();
        for surface in [Surface::Chat, Surface::Responses] {
            let mut headers = request();
            let mut meta = adapter
                .negotiate(Some(surface), &mut headers)
                .unwrap()
                .unwrap();
            assert_eq!(headers, [("x-request-id".to_owned(), "id".to_owned())]);
            assert_eq!(meta.headers(), "X-Keel-Output-Pacing: v1\r\n");
            for (count, expected) in [(37, 37), (0, 37), (u32::MAX, i32::MAX as u32)] {
                let chunk = EncodedChunk {
                    seq: 0,
                    payload: b"data: x\n\n".to_vec(),
                    output_tokens: None,
                    generated_tokens: count,
                    failed: false,
                    is_final: false,
                };
                assert_eq!(
                    meta.render(&chunk).unwrap(),
                    format!("keel-output-tokens: {expected}\n").as_bytes()
                );
            }
        }
    }

    #[test]
    fn private_headers_are_consumed_even_on_rejection() {
        let configured = OutputPacing::new(vec![b'k'; 32]).unwrap();
        let disabled = OutputPacing::default();
        let mut duplicate = request();
        duplicate.push(("x-keel-output-pacing-key".into(), "k".repeat(32)));
        let mut bad = request();
        bad[1].1 = "x".repeat(32);
        for (adapter, surface, mut headers) in [
            (&disabled, Surface::Chat, request()),
            (&configured, Surface::Messages, request()),
            (&configured, Surface::Responses, duplicate),
            (&configured, Surface::Responses, bad),
            (&configured, Surface::Chat, request()[1..].to_vec()),
        ] {
            let error = adapter
                .negotiate(Some(surface), &mut headers)
                .err()
                .unwrap();
            assert_eq!(error.http_status(), 503);
            assert_eq!(error.code, "output_pacing_unavailable");
            assert_eq!(headers, [("x-request-id".to_owned(), "id".to_owned())]);
        }
        assert!(
            disabled
                .negotiate(Some(Surface::Chat), &mut Vec::new())
                .unwrap()
                .is_none()
        );
    }
}
