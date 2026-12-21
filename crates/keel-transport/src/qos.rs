//! Bandwidth limits of background work: one token bucket per resource
//! instance (`QosConfig`).
//!
//! Only `Background` steps take tokens; `Expedited` and `Normal` work is
//! never held back and never charged. A resource serves its queue as
//! usual and checks the bucket only when the next step it would take is a
//! background one: with tokens left the step runs and its bytes are
//! charged (the balance may go negative — a large step need not wait for a
//! bucket of its size, and the debt delays the next one), otherwise the
//! resource leaves its background work queued, keeps serving more urgent
//! work, and sleeps until the bucket refills when there is none — it never
//! polls for tokens.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::backend::Step;
use crate::metrics::{self, QosStats};

/// How much unused allowance an idle resource keeps, in time at the limit.
const BURST: Duration = Duration::from_millis(10);

pub(crate) struct Limiter {
    /// Bytes per second.
    rate: f64,
    burst: f64,
    tokens: f64,
    last: Instant,
    stats: Arc<QosStats>,
}

impl Limiter {
    /// A bucket of `bytes_per_s`, when limited.
    pub fn new(bytes_per_s: Option<u64>, stats: impl FnOnce() -> Arc<QosStats>) -> Option<Limiter> {
        let rate = bytes_per_s? as f64;
        let burst = (rate * BURST.as_secs_f64()).max(1.0);
        Some(Limiter {
            rate,
            burst,
            tokens: burst,
            last: Instant::now(),
            stats: stats(),
        })
    }

    fn refill(&mut self, now: Instant) {
        let dt = now.saturating_duration_since(self.last).as_secs_f64();
        self.tokens = (self.tokens + dt * self.rate).min(self.burst);
        self.last = now;
    }

    /// Whether a background step may start now; when not, marks it as held
    /// back from now on.
    pub fn admit(&mut self, step: &mut Step, now: Instant) -> bool {
        // Refused work must reach its completion callback even while the
        // bucket is in debt. It consumes no bandwidth.
        if step.gate.admit().is_err() {
            return true;
        }
        self.refill(now);
        if self.tokens > 0.0 {
            self.charge(step, now);
            return true;
        }
        step.held.get_or_insert(now);
        false
    }

    /// Charges a background step that runs together with an admitted one
    /// (a merged call).
    pub fn charge(&mut self, step: &mut Step, now: Instant) {
        self.tokens -= step.len as f64;
        if let Some(since) = step.held.take() {
            metrics::add(
                &self.stats.wait_ns,
                now.saturating_duration_since(since).as_nanos() as u64,
            );
            metrics::add(&self.stats.throttled_bytes, step.len);
        }
    }

    /// The allowance an idle resource keeps: background work merged into one
    /// call should not exceed it, or the call outruns the limit.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub fn burst(&self) -> u64 {
        self.burst as u64
    }

    /// When the bucket next holds tokens.
    pub fn ready_at(&self) -> Instant {
        if self.tokens > 0.0 {
            return self.last;
        }
        // A little past the balance's return to zero, so the waker finds it
        // positive.
        self.last + Duration::from_secs_f64((1.0 - self.tokens) / self.rate)
    }
}

/// The earlier of two optional instants.
pub(crate) fn earliest(a: Option<Instant>, b: Option<Instant>) -> Option<Instant> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (x, None) | (None, x) => x,
    }
}
