//! Asynchronous model output parsing for an engine's active requests.

mod parse;
mod slot;

use std::collections::HashMap;
use std::sync::Arc;
use std::task::Waker;
use std::time::{Duration, Instant};

use keel_multithread::{Lane, Pool};
use keel_render::{FinishReason, OutputError, OutputEvent, OutputParser, Usage};
use keel_tokenize::Detokenizer;
use parking_lot::Mutex;

pub use slot::{PreparedStream, StreamCheckpoint, StreamSlot};

pub type RequestId = u64;

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamConfig {
    pub min_tokens: usize,
    pub flush: Duration,
    pub first_token_immediate: bool,
    pub max_retries: u8,
}

impl StreamConfig {
    /// Low-latency SSE flush profile for interactive/fast tiers.
    pub fn fast() -> Self {
        Self {
            min_tokens: 3,
            flush: Duration::from_millis(8),
            first_token_immediate: true,
            max_retries: 2,
        }
    }

    /// Standard SSE flush profile balancing batching efficiency and output smoothness.
    pub fn standard() -> Self {
        Self {
            min_tokens: 4,
            flush: Duration::from_millis(15),
            first_token_immediate: true,
            max_retries: 2,
        }
    }

    /// Selects a tier-aware default flush policy from a tier name.
    /// Tiers named `"fast"` (case-insensitive, or prefixed with `"fast-"` / `"fast_"`)
    /// use [`Self::fast`]; all other tiers use [`Self::standard`].
    pub fn for_tier(tier: &str) -> Self {
        let normalized = tier.trim();
        if normalized.eq_ignore_ascii_case("fast")
            || normalized
                .get(..5)
                .is_some_and(|p| p.eq_ignore_ascii_case("fast-") || p.eq_ignore_ascii_case("fast_"))
        {
            Self::fast()
        } else {
            Self::standard()
        }
    }
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self::standard()
    }
}

#[cfg(test)]
mod config_tests {
    use super::*;

    #[test]
    fn tier_aware_stream_config_profiles() {
        assert_eq!(StreamConfig::default(), StreamConfig::standard());
        assert_eq!(StreamConfig::standard().min_tokens, 4);
        assert_eq!(StreamConfig::standard().flush, Duration::from_millis(15));
        assert_eq!(StreamConfig::fast().min_tokens, 3);
        assert_eq!(StreamConfig::fast().flush, Duration::from_millis(8));
        assert_eq!(StreamConfig::for_tier("fast"), StreamConfig::fast());
        assert_eq!(StreamConfig::for_tier("FAST"), StreamConfig::fast());
        assert_eq!(StreamConfig::for_tier("fast-v2"), StreamConfig::fast());
        assert_eq!(StreamConfig::for_tier("fast_tier"), StreamConfig::fast());
        assert_eq!(StreamConfig::for_tier("standard"), StreamConfig::standard());
        assert_eq!(StreamConfig::for_tier("batch"), StreamConfig::standard());
    }
}

pub struct StreamInit {
    pub parser: Box<dyn OutputParser>,
    pub detokenizer: Detokenizer,
    pub stop: Vec<String>,
}

// Preserve signed zero and non-finite model scores across JSON codecs.
mod score_bits {
    pub fn serialize<S: serde::Serializer>(x: &f32, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_u32(x.to_bits())
    }

    pub fn deserialize<'de, D: serde::Deserializer<'de>>(d: D) -> Result<f32, D::Error> {
        serde::Deserialize::deserialize(d).map(f32::from_bits)
    }
}

mod candidate_bits {
    pub fn serialize<S: serde::Serializer>(v: &[(u32, f32)], s: S) -> Result<S::Ok, S::Error> {
        s.collect_seq(v.iter().map(|(id, x)| (*id, x.to_bits())))
    }

    pub fn deserialize<'de, D: serde::Deserializer<'de>>(
        d: D,
    ) -> Result<Vec<(u32, f32)>, D::Error> {
        let bits: Vec<(u32, u32)> = serde::Deserialize::deserialize(d)?;
        Ok(bits
            .into_iter()
            .map(|(id, x)| (id, f32::from_bits(x)))
            .collect())
    }
}

/// Raw per-token log-probability record supplied by an inference engine before detokenization.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq)]
pub struct RawTokenLogprob {
    #[serde(with = "score_bits")]
    pub logprob: f32,
    #[serde(with = "candidate_bits")]
    pub top_logprobs: Vec<(u32, f32)>,
}

/// One top-k candidate log-probability entry resolved to UTF-8 text and raw vocabulary bytes.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq)]
pub struct TopLogprob {
    pub token: String,
    #[serde(with = "score_bits")]
    pub logprob: f32,
    pub bytes: Vec<u8>,
}

/// One emitted content token's resolved log-probability record.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq)]
pub struct TokenLogprobInfo {
    pub token: String,
    #[serde(with = "score_bits")]
    pub logprob: f32,
    pub bytes: Vec<u8>,
    pub top_logprobs: Vec<TopLogprob>,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq)]
pub enum StreamEvent {
    Output(OutputEvent),
    /// Scores for the immediately preceding content event in this send.
    Logprobs(Vec<TokenLogprobInfo>),
    Usage(Usage),
    StopSequence(String),
    Finish(FinishReason),
    #[serde(skip)]
    Error(OutputError),
}

pub trait ChunkSink: Send + Sync {
    /// One worker at a time sends a request's events in order. This call must not block.
    fn send(&self, req: RequestId, events: Vec<StreamEvent>);

    /// Token counts for the corresponding emitted text, prior to surface filtering.
    /// Missing counts indicate output without an exact source token mapping.
    fn send_counted(&self, req: RequestId, events: Vec<StreamEvent>, _counts: &[Option<u32>]) {
        self.send(req, events);
    }

    /// Cumulative parser usage at each event, including control and tool tokens.
    fn send_progress(
        &self,
        req: RequestId,
        events: Vec<StreamEvent>,
        counts: &[Option<u32>],
        _generated: &[u32],
    ) {
        self.send_counted(req, events, counts);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Feedback {
    Retry {
        req: RequestId,
        epoch: u32,
        from: usize,
    },
    Stop {
        req: RequestId,
        at: usize,
    },
    Fail {
        req: RequestId,
        error: OutputError,
        category: &'static str,
    },
    Done {
        req: RequestId,
    },
}

#[derive(Default)]
struct StreamSignals {
    feedback: Vec<(u64, Feedback)>,
    // A wake and its scheduling hint are published under the same lock.
    // Producers must release the slot log first: next_deadline reads pending
    // slots while holding this lock.
    changed: Vec<(RequestId, u64)>,
    waker: Option<Arc<Waker>>,
}

impl StreamSignals {
    fn wake(waker: Option<Arc<Waker>>) {
        if let Some(waker) = waker {
            waker.wake_by_ref();
        }
    }
}

// A short contiguous block amortizes deadline updates when tokens arrive
// in decode batches and bounds the amount of cold metadata read per expiry.
const BLOCK: usize = 64;

struct Admitted {
    slot: Arc<StreamSlot>,
    deadline: Option<Instant>,
}

pub struct StreamTable {
    pool: Pool,
    lane: Lane,
    positions: HashMap<RequestId, usize>,
    order: Vec<Admitted>,
    deadlines: Vec<Option<Instant>>,
    earliest: Option<Instant>,
    changed: Vec<(RequestId, u64)>,
    candidates: Vec<usize>,
    next: usize,
    next_generation: u64,
    signals: Arc<Mutex<StreamSignals>>,
}

impl StreamTable {
    pub fn new(pool: &Pool, lane: Lane) -> Self {
        Self {
            pool: pool.clone(),
            lane,
            positions: HashMap::new(),
            order: Vec::new(),
            deadlines: Vec::new(),
            earliest: None,
            changed: Vec::new(),
            candidates: Vec::new(),
            next: 0,
            next_generation: 1,
            signals: Arc::default(),
        }
    }

    /// Route notifications to the owning loop. Every installed waker gets an initial wake so
    /// the loop can drive work queued before attachment. Pass `None` to detach.
    pub fn set_waker(&mut self, waker: Option<Waker>) {
        let waker = waker.map(Arc::new);
        let previous = std::mem::replace(&mut self.signals.lock().waker, waker.clone());
        drop(previous);
        StreamSignals::wake(waker);
    }

    /// Admits a request stream slot. If a residual slot with the same ID is still present
    /// (e.g. recently aborted and awaiting feedback drain), it is retired and replaced safely.
    pub fn admit(
        &mut self,
        req: RequestId,
        init: StreamInit,
        config: StreamConfig,
        sink: Arc<dyn ChunkSink>,
    ) -> Arc<StreamSlot> {
        let generation = self.next_generation;
        self.next_generation = self.next_generation.wrapping_add(1).max(1);
        let slot = Arc::new(StreamSlot::new(
            req,
            generation,
            self.pool.group(&self.lane),
            init,
            config,
            sink,
            self.signals.clone(),
        ));
        let entry = Admitted {
            slot: slot.clone(),
            deadline: None,
        };
        if let Some(&index) = self.positions.get(&req) {
            let old = std::mem::replace(&mut self.order[index], entry);
            old.slot.retire();
            if old.deadline.is_some() {
                self.refresh_block(index / BLOCK);
                self.refresh_minimum();
            }
            let old_gen = old.slot.generation();
            let mut signals = self.signals.lock();
            signals
                .changed
                .retain(|&(_, generation)| generation != old_gen);
            signals
                .feedback
                .retain(|(slot_gen, _)| *slot_gen != old_gen);
        } else {
            self.positions.insert(req, self.order.len());
            if self.order.len().is_multiple_of(BLOCK) {
                self.deadlines.push(None);
            }
            self.order.push(entry);
        }
        slot
    }

    pub fn get(&self, req: RequestId) -> Option<&Arc<StreamSlot>> {
        self.positions
            .get(&req)
            .map(|&index| &self.order[index].slot)
    }

    /// Detach a previous owner before asynchronous setup of a replacement with the same ID.
    /// A sink already executing may still enqueue frames, so consumers must check ownership too.
    pub fn retire(&mut self, req: RequestId) {
        if let Some(index) = self.positions.remove(&req) {
            self.order[index].slot.retire();
            self.compact();
        }
    }

    /// Detach all producers during owner teardown, retaining the lane and installed waker.
    pub fn clear(&mut self) {
        for entry in self.order.drain(..) {
            entry.slot.retire();
        }
        self.positions.clear();
        self.deadlines.clear();
        self.earliest = None;
        self.next = 0;
        let mut signals = self.signals.lock();
        signals.feedback.clear();
        signals.changed.clear();
    }

    /// Revisit changed slots and expired timers, retaining round-robin admission order.
    pub fn schedule(&mut self) {
        let len = self.order.len();
        if len == 0 {
            return;
        }
        std::mem::swap(&mut self.changed, &mut self.signals.lock().changed);
        let start = self.next;
        self.next = (start + 1) % len;
        if self.changed.is_empty() && self.earliest.is_none() {
            return;
        }
        let now = Instant::now();
        // A dense wave costs less to visit directly than to sort by admission.
        let cutoff = len.div_ceil(4);
        if self.changed.len() < cutoff {
            for &(req, generation) in &self.changed {
                if let Some(&i) = self.positions.get(&req)
                    && self.order[i].slot.generation() == generation
                {
                    self.candidates.push(i);
                }
            }
            if self.earliest.is_some_and(|at| at <= now) {
                for (block, deadline) in self.deadlines.iter().enumerate() {
                    if self.candidates.len() >= cutoff {
                        break;
                    }
                    if deadline.is_some_and(|at| at <= now) {
                        let base = block * BLOCK;
                        for i in base..(base + BLOCK).min(len) {
                            if self.order[i].deadline.is_some_and(|at| at <= now) {
                                self.candidates.push(i);
                            }
                        }
                    }
                }
            }
        }
        if self.changed.len() >= cutoff || self.candidates.len() >= cutoff {
            let (before, after) = self.order.split_at_mut(start);
            for entry in after.iter_mut().chain(before) {
                entry.deadline = entry.slot.schedule(now);
            }
            self.reindex();
        } else {
            self.candidates
                .sort_unstable_by_key(|i| i.wrapping_sub(start));
            self.candidates.dedup();
            let mut dirty = None;
            for k in 0..self.candidates.len() {
                let i = self.candidates[k];
                let entry = &mut self.order[i];
                let next = entry.slot.schedule(now);
                if next != entry.deadline {
                    entry.deadline = next;
                    if let Some(old) = dirty.replace(i / BLOCK)
                        && old != i / BLOCK
                    {
                        self.refresh_block(old);
                    }
                }
            }
            if let Some(block) = dirty {
                self.refresh_block(block);
                self.refresh_minimum();
            }
        }
        self.changed.clear();
        self.candidates.clear();
    }

    fn refresh_block(&mut self, block: usize) {
        let start = block * BLOCK;
        self.deadlines[block] = self.order[start..(start + BLOCK).min(self.order.len())]
            .iter()
            .filter_map(|entry| entry.deadline)
            .min();
    }

    fn refresh_minimum(&mut self) {
        self.earliest = self.deadlines.iter().copied().flatten().min();
    }

    fn reindex(&mut self) {
        self.deadlines.truncate(self.len().div_ceil(BLOCK));
        for block in 0..self.deadlines.len() {
            self.refresh_block(block);
        }
        self.refresh_minimum();
    }

    /// Include pending publications even if a worker released its claim after
    /// schedule() took its batch. A later publication wakes the owner.
    pub fn next_deadline(&self) -> Option<Instant> {
        let mut next = self.earliest;
        for &(req, generation) in &self.signals.lock().changed {
            if let Some(slot) = self.get(req)
                && slot.generation() == generation
                && let Some(at) = slot.next_deadline()
            {
                next = Some(next.map_or(at, |d| d.min(at)));
            }
        }
        next
    }

    /// Deliver pending feedback, removing a request after its terminal feedback is delivered.
    pub fn drain_feedback(&mut self, mut receive: impl FnMut(Feedback)) {
        let feedback = std::mem::take(&mut self.signals.lock().feedback);
        let len = self.len();
        for (slot_gen, item) in feedback {
            let req = match &item {
                Feedback::Retry { req, .. }
                | Feedback::Stop { req, .. }
                | Feedback::Fail { req, .. }
                | Feedback::Done { req } => *req,
            };
            let Some(slot) = self.get(req) else { continue };
            if slot.generation() != slot_gen
                || matches!(item, Feedback::Retry { epoch, .. } if !slot.awaiting_retry(epoch))
            {
                continue;
            }
            let terminal = matches!(item, Feedback::Done { .. } | Feedback::Fail { .. });
            receive(item);
            if terminal {
                self.positions.remove(&req);
            }
        }
        if self.len() != len {
            self.compact();
        }
    }

    fn compact(&mut self) {
        let mut kept = 0;
        let mut next = 0;
        self.order.retain(|entry| {
            let req = entry.slot.req;
            let Some(position) = self.positions.get_mut(&req) else {
                return false;
            };
            next += usize::from(*position < self.next);
            *position = kept;
            kept += 1;
            true
        });
        if !self.deadlines.is_empty() {
            self.reindex();
        }
        self.signals
            .lock()
            .changed
            .retain(|(req, _)| self.positions.contains_key(req));
        self.next = if next < self.order.len() { next } else { 0 };
    }

    pub fn len(&self) -> usize {
        self.positions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }
}

impl Drop for StreamTable {
    fn drop(&mut self) {
        self.set_waker(None);
        self.clear();
    }
}

/// Reject undeclared labels and keep the vocabulary bounded per parser.
fn parser_code(code: &'static str, declared: &[&str]) -> &'static str {
    if matches!(
        code,
        "tool_choice_violation" | "tool_schema_violation" | "stream_checkpoint"
    ) {
        code
    } else {
        declared_code(code, declared)
    }
}

fn declared_code(code: &'static str, declared: &[&str]) -> &'static str {
    if declared.len() <= 32
        && (1..=48).contains(&code.len())
        && code
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        && declared.contains(&code)
    {
        code
    } else {
        "other"
    }
}

#[test]
fn parser_diagnostics_only_emit_the_declared_vocabulary() {
    let labels = ["custom_syntax", "private data"];
    assert_eq!(parser_code("custom_syntax", &labels), "custom_syntax");
    assert_eq!(parser_code("custom_syntax", &[]), "other");
    assert_eq!(parser_code("private data", &labels), "other");
    assert_eq!(
        parser_code("custom_syntax", &["custom_syntax"; 33]),
        "other"
    );
}
