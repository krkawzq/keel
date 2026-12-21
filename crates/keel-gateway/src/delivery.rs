//! Per-tier measurements at the gateway's successful HTTP socket write boundary.
//! Samples never feed back into admission or capacity settings.
use parking_lot::Mutex;
use serde::Serialize;
use std::{
    collections::{BTreeMap, VecDeque},
    sync::Arc,
    time::{Duration, Instant},
};

const MAX_TIERS: usize = 64;
const MAX_TIER_BYTES: usize = 128;
const MAX_SAMPLES: usize = 1024;
const WINDOW: Duration = Duration::from_secs(60);

type Bucket = Arc<Mutex<Tier>>;

#[derive(Clone, Default)]
pub struct DeliveryMetrics {
    tiers: Arc<Mutex<BTreeMap<String, Bucket>>>,
    overflow: Bucket,
    configured: bool,
}

#[derive(Clone, Default)]
struct Tier {
    totals: Totals,
    recent: VecDeque<Sample>,
}

#[derive(Clone)]
struct Sample {
    at: Instant,
    first_us: Option<u64>,
    max_gap_us: Option<u64>,
    tail_us: Option<u64>,
    aligned: bool,
    tps: Option<f64>,
}

#[derive(Clone, Default, Serialize)]
pub struct Totals {
    pub started: u64,
    pub active: u64,
    pub completed_streams: u64,
    pub completed_buffered: u64,
    pub cancelled: u64,
    pub rejected: u64,
    pub abandoned: u64,
    pub failed: u64,
    pub unaligned_streams: u64,
    pub insufficient_span_streams: u64,
}

#[derive(Debug, Serialize)]
pub struct Percentiles<T> {
    pub samples: usize,
    pub p05: Option<T>,
    pub p50: Option<T>,
    pub p95: Option<T>,
    pub p99: Option<T>,
    pub max: Option<T>,
}

fn distribution<T: Copy + PartialOrd>(values: impl Iterator<Item = T>) -> Percentiles<T> {
    let mut sorted: Vec<_> = values.collect();
    sorted.sort_unstable_by(|a, b| a.partial_cmp(b).expect("finite delivery observation"));
    let n = sorted.len();
    let at = |p: usize| {
        sorted
            .get((n * p).div_ceil(100usize).saturating_sub(1))
            .copied()
    };
    Percentiles {
        samples: n,
        p05: at(5),
        p50: at(50),
        p95: at(95),
        p99: at(99),
        max: sorted.last().copied(),
    }
}

#[derive(Serialize)]
pub struct TierDelivery {
    /// None collects excess and oversized tier labels.
    pub tier: Option<String>,
    #[serde(flatten)]
    pub totals: Totals,
    pub recent_streams: usize,
    pub recent_unaligned: usize,
    pub recent_short_spans: usize,
    pub output_tail_us: Percentiles<u64>,
    pub ttft_us: Percentiles<u64>,
    pub max_output_gap_us: Percentiles<u64>,
    pub output_tokens_per_second: Percentiles<f64>,
}

#[derive(Serialize)]
pub struct DeliverySnapshot {
    pub window_seconds: u64,
    pub max_samples_per_tier: usize,
    pub groups: Vec<TierDelivery>,
}

impl DeliveryMetrics {
    /// Reserve the label space for configured tiers. Unknown labels share a
    /// single anonymous bucket. An empty list allows bounded dynamic discovery.
    pub fn for_tiers<'a>(names: impl IntoIterator<Item = &'a str>) -> Self {
        let mut groups = BTreeMap::new();
        let mut configured = false;
        for tier in names {
            configured = true;
            if tier.len() <= MAX_TIER_BYTES && groups.len() < MAX_TIERS {
                groups.entry(tier.to_owned()).or_default();
            }
        }
        Self {
            tiers: Arc::new(Mutex::new(groups)),
            configured,
            ..Self::default()
        }
    }

    /// Preserve prior delivery counters and allocate labels for new tiers.
    pub fn register_tiers<'a>(&self, names: impl IntoIterator<Item = &'a str>) {
        let mut tiers = self.tiers.lock();
        for name in names {
            if tiers.len() < MAX_TIERS && name.len() <= MAX_TIER_BYTES {
                tiers.entry(name.to_owned()).or_default();
            }
        }
    }

    /// Only operator-configured tier names can appear in an access record.
    pub(crate) fn configured_tier(&self, tier: &str) -> bool {
        self.configured && self.tiers.lock().contains_key(tier)
    }

    pub(crate) fn begin(&self, tier: &str, now: Instant) -> Probe {
        let bucket = {
            let mut tiers = self.tiers.lock();
            if let Some(row) = tiers.get(tier) {
                row.clone()
            } else if self.configured || tiers.len() >= MAX_TIERS || tier.len() > MAX_TIER_BYTES {
                self.overflow.clone()
            } else {
                tiers.entry(tier.to_owned()).or_default().clone()
            }
        };
        {
            let mut row = bucket.lock();
            row.totals.started += 1;
            row.totals.active += 1;
        }
        let mut probe = Probe::new(now);
        probe.bucket = Some(bucket);
        probe
    }

    /// Lifetime counters and a bounded sample of successfully finished streams.
    pub fn snapshot(&self) -> DeliverySnapshot {
        self.at(Instant::now())
    }

    fn at(&self, now: Instant) -> DeliverySnapshot {
        // Sort and serialize outside the request completion lock.
        let tiers = self.tiers.lock().clone();
        let overflow =
            (self.overflow.lock().totals.started > 0).then(|| (None, self.overflow.clone()));
        let groups = overflow
            .into_iter()
            .chain(tiers.into_iter().map(|(name, bucket)| (Some(name), bucket)))
            .map(|(tier, bucket)| {
                let bucket = bucket.lock().clone();
                let recent: Vec<_> = bucket
                    .recent
                    .iter()
                    .filter(|s| now.saturating_duration_since(s.at) < WINDOW)
                    .collect();
                TierDelivery {
                    tier,
                    totals: bucket.totals,
                    recent_streams: recent.len(),
                    recent_unaligned: recent.iter().filter(|s| !s.aligned).count(),
                    recent_short_spans: recent
                        .iter()
                        .filter(|s| s.aligned && s.tps.is_none())
                        .count(),
                    output_tail_us: distribution(recent.iter().filter_map(|s| s.tail_us)),
                    ttft_us: distribution(recent.iter().filter_map(|s| s.first_us)),
                    max_output_gap_us: distribution(recent.iter().filter_map(|s| s.max_gap_us)),
                    output_tokens_per_second: distribution(recent.iter().filter_map(|s| s.tps)),
                }
            })
            .collect();
        DeliverySnapshot {
            window_seconds: WINDOW.as_secs(),
            max_samples_per_tier: MAX_SAMPLES,
            groups,
        }
    }
}

pub(crate) struct Probe {
    bucket: Option<Bucket>,
    visible_tokens: Option<u64>,
    start: Instant,
    first: Option<Instant>,
    last: Option<Instant>,
    progress_origin: Option<u64>,
    longest: Option<Duration>,
    after_first: Option<u64>,
    failed: bool,
    finished: bool,
}

fn micros(d: Duration) -> u64 {
    d.as_micros().min(u128::from(u64::MAX)) as u64
}

impl Probe {
    pub(crate) fn new(start: Instant) -> Self {
        Self {
            bucket: None,
            visible_tokens: Some(0),
            start,
            first: None,
            last: None,
            progress_origin: None,
            longest: None,
            after_first: Some(0),
            failed: false,
            finished: false,
        }
    }

    pub(crate) fn delivered(&self) -> Option<u64> {
        self.visible_tokens
    }

    pub(crate) fn first(&self) -> Option<Instant> {
        self.first
    }

    pub(crate) fn failed(&self) -> bool {
        self.failed
    }

    pub(crate) fn wrote(&mut self, tokens: Option<u32>, failed: bool, now: Instant) {
        self.failed |= failed;
        if failed || tokens == Some(0) {
            return;
        }
        self.visible_tokens = self
            .visible_tokens
            .zip(tokens)
            .and_then(|(sum, n)| sum.checked_add(u64::from(n)));
        if let Some(prev) = self.last {
            let gap = now.saturating_duration_since(prev);
            self.longest = Some(self.longest.unwrap_or_default().max(gap));
            self.after_first = self
                .after_first
                .zip(tokens)
                .and_then(|(sum, n)| sum.checked_add(u64::from(n)));
        } else {
            self.first = Some(now);
            if tokens.is_none() {
                self.after_first = None;
            }
        }
        self.last = Some(now);
    }

    fn rate(&self) -> Option<f64> {
        // The first output frame can contain several tokens. All precede
        // the measured interval and must be excluded from its numerator.
        self.first
            .zip(self.last)
            .zip(self.after_first)
            .and_then(|((first, last), tokens)| {
                let span = last.saturating_duration_since(first);
                (!span.is_zero()).then(|| tokens as f64 / span.as_secs_f64())
            })
    }

    fn output_tail(&self, now: Instant) -> Option<Duration> {
        self.last.map(|last| now.saturating_duration_since(last))
    }

    pub(crate) fn describe(
        &self,
        mut event: keel_observability::Event,
        now: Instant,
    ) -> keel_observability::Event {
        if let Some(first) = self.first {
            event = event.duration("ttft_us", first.saturating_duration_since(self.start));
        }
        if let Some(gap) = self.longest {
            event = event.duration("max_output_gap_us", gap);
        }
        if let Some(tail) = self.output_tail(now) {
            event = event.duration("output_tail_us", tail);
        }
        if let Some(rate) = self.rate() {
            event = event.float("delivery_tps", rate);
        }
        if let Some(n) = self.visible_tokens {
            event = event.num("visible_output_tokens", n);
        }
        event.flag("tokens_aligned", self.visible_tokens.is_some())
    }

    pub(crate) fn progress(
        &mut self,
        mut e: keel_observability::Event,
        now: Instant,
    ) -> keel_observability::Event {
        e = e.flag("tokens_aligned", self.visible_tokens.is_some());
        if let Some(first) = self.first {
            e = e.duration("ttft_us", first.saturating_duration_since(self.start));
        }
        if let Some(last) = self.last {
            e = e.num(
                "last_visible_write_us",
                self.progress_origin
                    .get_or_insert_with(|| {
                        keel_observability::now_us()
                            .saturating_sub(micros(now.saturating_duration_since(self.start)))
                    })
                    .saturating_add(micros(last.saturating_duration_since(self.start))),
            );
        }
        if let Some(gap) = self.longest {
            e = e.duration("max_output_gap_us", gap);
        }
        if let Some(tps) = self.rate() {
            e = e.float("delivery_tps", tps);
        }
        e
    }
    pub(crate) fn incomplete(mut self, rejected: bool) {
        self.finished = true;
        if let Some(bucket) = &self.bucket {
            let mut row = bucket.lock();
            row.totals.active -= 1;
            if rejected {
                row.totals.rejected += 1;
            } else {
                row.totals.abandoned += 1;
            }
        }
    }
    pub(crate) fn fail(mut self) {
        self.finished = true;
        if let Some(bucket) = &self.bucket {
            let mut row = bucket.lock();
            row.totals.active -= 1;
            row.totals.failed += 1;
        }
    }

    pub(crate) fn finish(mut self, status: u16, stream: bool, now: Instant) {
        if self.failed || status >= 400 {
            return self.fail();
        }
        self.finished = true;
        let Some(bucket) = &self.bucket else { return };
        let mut row = bucket.lock();
        row.totals.active -= 1;
        if !stream {
            row.totals.completed_buffered += 1;
            return;
        }
        row.totals.completed_streams += 1;
        let tps = self.rate();
        if self.after_first.is_none() {
            row.totals.unaligned_streams += 1;
        } else if tps.is_none() {
            row.totals.insufficient_span_streams += 1;
        }
        if row.recent.len() == MAX_SAMPLES {
            row.recent.pop_front();
        }
        row.recent.push_back(Sample {
            at: now,
            first_us: self
                .first
                .map(|at| micros(at.saturating_duration_since(self.start))),
            max_gap_us: self.longest.map(micros),
            tail_us: self.output_tail(now).map(micros),
            aligned: self.after_first.is_some(),
            tps,
        });
    }
}

impl Drop for Probe {
    fn drop(&mut self) {
        if !self.finished {
            let Some(bucket) = &self.bucket else { return };
            let mut row = bucket.lock();
            row.totals.active -= 1;
            row.totals.cancelled += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terminal_wait_includes_silence_after_last_visible_write() {
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let mut stream = Probe::new(start);
        stream.wrote(Some(0), false, at(10));
        assert_eq!(stream.output_tail(at(11)), None);
        stream.wrote(Some(2), false, at(15));
        stream.wrote(Some(1), false, at(25));
        stream.wrote(Some(0), false, at(500));
        stream.wrote(None, true, at(30_025));
        assert_eq!(
            stream.output_tail(at(30_025)),
            Some(Duration::from_secs(30))
        );
        assert_eq!(stream.longest, Some(Duration::from_millis(10)));
        assert_eq!(stream.rate(), Some(100.0));
    }

    #[test]
    fn per_stream_rates_exclude_initial_burst_and_control_frames() {
        let metrics = DeliveryMetrics::default();
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let mut stream = metrics.begin("fast", start);
        stream.wrote(Some(0), false, at(1));
        stream.wrote(Some(4), false, at(20));
        stream.wrote(Some(3), false, at(35));
        stream.wrote(Some(2), false, at(70));
        stream.wrote(Some(0), false, at(200));
        stream.finish(200, true, at(300));
        let result = metrics.at(at(301));
        let fast = &result.groups[0];
        assert_eq!(fast.output_tokens_per_second.p50, Some(100.0));
        assert_eq!(fast.ttft_us.p95, Some(20_000));
        assert_eq!(fast.max_output_gap_us.max, Some(35_000));
        let expired = metrics.at(at(60_300));
        assert_eq!(expired.groups[0].ttft_us.p95, None);
        assert_eq!(expired.groups[0].totals.completed_streams, 1);
    }

    #[test]
    fn missing_rates_errors_and_drops_are_counted_separately() {
        let metrics = DeliveryMetrics::default();
        let start = Instant::now();
        let at = start + Duration::from_millis(1);
        let mut first = metrics.begin("normal", start);
        first.wrote(None, false, start);
        first.wrote(Some(5), false, at);
        first.finish(200, true, at);
        let mut short = metrics.begin("normal", start);
        short.wrote(Some(2), false, at);
        short.finish(200, true, at);
        let mut failed = metrics.begin("normal", start);
        failed.wrote(Some(2), false, at);
        failed.wrote(Some(0), true, at);
        failed.finish(200, true, at);
        metrics.begin("normal", start).finish(429, false, at);
        drop(metrics.begin("normal", start));
        let result = metrics.at(at);
        let group = &result.groups[0];
        assert_eq!(group.output_tokens_per_second.samples, 0);
        assert_eq!(group.ttft_us.samples, 2);
        assert_eq!(
            (
                group.recent_streams,
                group.recent_unaligned,
                group.recent_short_spans
            ),
            (2, 1, 1)
        );
        assert_eq!(group.output_tail_us.samples, 2);
        assert_eq!(group.totals.unaligned_streams, 1);
        assert_eq!(group.totals.insufficient_span_streams, 1);
        assert_eq!(group.totals.started, 5);
        assert_eq!(group.totals.failed, 2);
        assert_eq!(group.totals.cancelled, 1);
        assert_eq!(group.totals.active, 0);
    }

    #[test]
    fn configured_tiers_do_not_admit_arbitrary_header_labels() {
        let metrics = DeliveryMetrics::for_tiers(["fast", "normal"]);
        let now = Instant::now();
        for i in 0..100 {
            metrics
                .begin(&format!("unknown-{i}"), now)
                .finish(400, false, now);
        }
        metrics.begin("fast", now).finish(200, false, now);
        let groups = metrics.at(now).groups;
        assert_eq!(groups.len(), 3);
        assert_eq!(groups[0].totals.failed, 100);
        assert_eq!(groups[1].tier.as_deref(), Some("fast"));
        assert_eq!(groups[1].totals.completed_buffered, 1);
    }

    #[test]
    fn window_and_header_label_cardinality_are_bounded() {
        let metrics = DeliveryMetrics::default();
        let now = Instant::now();
        for n in 0..(MAX_SAMPLES + 1) {
            let mut stream = metrics.begin("first", now);
            stream.wrote(Some(1), false, now + Duration::from_micros(n as u64));
            stream.finish(200, true, now + Duration::from_secs(1));
        }
        for n in 0..MAX_TIERS * 2 {
            drop(metrics.begin(&format!("extra-{n}"), now));
        }
        let result = metrics.at(now + Duration::from_secs(2));
        assert_eq!(result.groups.len(), MAX_TIERS + 1);
        let first = result
            .groups
            .iter()
            .find(|g| g.tier.as_deref() == Some("first"))
            .unwrap();
        assert_eq!(first.recent_streams, MAX_SAMPLES);
        assert_eq!(first.ttft_us.p50, Some(512));
        assert!(result.groups[0].tier.is_none());
    }
}
