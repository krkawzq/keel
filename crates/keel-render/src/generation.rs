//! Common sampling defaults and request validation for a single completion.
use crate::{Generation, RenderError, compat::sampling::clamp};
use keel_protocol::Request;
use std::sync::Arc;

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sampling {
    pub default_tokens: u32,
    pub max_tokens: u32,
    pub max_stop_strings: usize,
    pub max_top_logprobs: u8,
    pub temperature: f64,
    pub top_p: f64,
    #[serde(skip)]
    pub banned_tokens: Arc<[u32]>,
}
impl Default for Sampling {
    fn default() -> Self {
        Self {
            default_tokens: 1024,
            max_tokens: u32::MAX,
            max_stop_strings: 16,
            max_top_logprobs: 20,
            temperature: 1.,
            top_p: 1.,
            banned_tokens: Arc::from([]),
        }
    }
}
impl Sampling {
    /// Reject invalid live defaults before publishing a new request renderer.
    pub fn validate(&self) -> Result<(), String> {
        if self.max_tokens == 0
            || self.default_tokens == 0
            || !(0.0..=2.0).contains(&self.temperature)
            || !(0.0 < self.top_p && self.top_p <= 1.0)
        {
            return Err("invalid token limit or sampling defaults".into());
        }
        Ok(())
    }

    pub fn resolve(self, request: &Request) -> Result<Generation, RenderError> {
        if let Some(n) = request.n {
            if n <= 0 {
                return Err(RenderError::new(
                    "invalid_n",
                    Some("n".into()),
                    format!("n must be 1, got {n}"),
                ));
            }
            if n > 1 {
                return Err(RenderError::new(
                    "unsupported_n",
                    Some("n".into()),
                    format!("only n=1 is supported, got {n}"),
                ));
            }
        }
        let seed = match request.seed {
            Some(seed) if seed < 0 => {
                return Err(RenderError::new(
                    "invalid_seed",
                    Some("seed".into()),
                    format!("seed must be non-negative, got {seed}"),
                ));
            }
            Some(seed) => Some(seed as u64),
            None => None,
        };
        let max_tokens = request
            .max_completion_tokens
            .unwrap_or(i64::from(self.default_tokens))
            .clamp(1, i64::from(self.max_tokens.max(1))) as u32;

        Ok(Generation {
            max_tokens,
            temperature: clamp(request.temperature, self.temperature, 0., 2.),
            top_p: clamp(request.top_p, self.top_p, f64::from(f32::MIN_POSITIVE), 1.),
            top_k: request
                .top_k
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0),
            min_p: request.min_p.map(|v| clamp(Some(v), 0.0, 0.0, 1.0)),
            presence_penalty: clamp(request.presence_penalty, 0.0, -2.0, 2.0),
            frequency_penalty: clamp(request.frequency_penalty, 0.0, -2.0, 2.0),
            repetition_penalty: request.repetition_penalty.map(|v| {
                clamp(
                    Some(v),
                    1.0,
                    f64::from(f32::MIN_POSITIVE),
                    f64::from(f32::MAX),
                )
            }),
            seed,
            stop: request
                .stop
                .iter()
                .flatten()
                .filter(|s| !s.is_empty())
                .take(self.max_stop_strings)
                .cloned()
                .collect(),
            logprobs: request
                .logprobs
                .unwrap_or(request.top_logprobs.is_some())
                .then(|| {
                    request
                        .top_logprobs
                        .unwrap_or(0)
                        .clamp(0, i64::from(self.max_top_logprobs)) as u8
                }),

            thinking_budget: None,
            banned_tokens: self.banned_tokens,
            constraint: None,
            control_gate: None,
        })
    }
}
