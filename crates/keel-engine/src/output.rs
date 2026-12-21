use keel_render::FinishReason;
use keel_stream::{RawTokenLogprob, StreamSlot};

/// Nonblocking destination of a request's committed tokens.
pub trait Output: Send + Sync {
    /// Appends tokens for this epoch. Returns false if the epoch is no longer open.
    fn append(&self, epoch: u32, tokens: &[u32]) -> bool;
    /// Appends tokens together with optional parallel per-token log-probabilities.
    fn append_with_logprobs(
        &self,
        epoch: u32,
        tokens: &[u32],
        _logprobs: &[Option<RawTokenLogprob>],
    ) -> bool {
        self.append(epoch, tokens)
    }
    /// Opt in only when the owner routes terminal feedback to Replica::feedback.
    fn waits_for_feedback(&self) -> bool {
        false
    }
    fn finish_batch(
        &self,
        epoch: u32,
        tokens: &[u32],
        scores: &[Option<RawTokenLogprob>],
        reason: FinishReason,
    ) -> bool {
        (tokens.is_empty() || self.append_with_logprobs(epoch, tokens, scores))
            && self.finish(epoch, reason)
    }
    fn abort_epoch(&self, epoch: u32) {
        let _ = self.finish(epoch, FinishReason::Abort);
    }
    /// Ends this epoch. Returns false if the epoch is no longer open.
    fn finish(&self, epoch: u32, reason: FinishReason) -> bool;
}

impl Output for StreamSlot {
    fn append(&self, epoch: u32, tokens: &[u32]) -> bool {
        StreamSlot::append(self, epoch, tokens)
    }

    fn append_with_logprobs(
        &self,
        epoch: u32,
        tokens: &[u32],
        logprobs: &[Option<RawTokenLogprob>],
    ) -> bool {
        StreamSlot::append_with_logprobs(self, epoch, tokens, logprobs)
    }

    fn waits_for_feedback(&self) -> bool {
        self.retries_enabled()
    }
    fn finish_batch(
        &self,
        epoch: u32,
        tokens: &[u32],
        scores: &[Option<RawTokenLogprob>],
        reason: FinishReason,
    ) -> bool {
        StreamSlot::finish_batch(self, epoch, tokens, scores, reason)
    }
    fn abort_epoch(&self, _epoch: u32) {
        self.abort();
    }

    fn finish(&self, epoch: u32, reason: FinishReason) -> bool {
        StreamSlot::finish(self, epoch, reason)
    }
}
