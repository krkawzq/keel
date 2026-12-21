//! Exact nearest-rank percentiles. Repeated gaps are counted once per batch.
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Debug, Default)]
struct Samples {
    counts: BTreeMap<u64, u64>,
    n: u64,
}
impl Samples {
    fn add(&mut self, value: u64, n: u64) {
        if n > 0 {
            *self.counts.entry(value).or_default() += n;
            self.n += n;
        }
    }
    fn pct(&self, p: u64) -> Option<u64> {
        let mut rank = (u128::from(self.n) * u128::from(p)).div_ceil(100) as u64;
        for (&value, &n) in &self.counts {
            if n >= rank {
                return Some(value);
            }
            rank -= n;
        }
        None
    }
}

#[derive(Debug, Default)]
pub struct Metrics {
    ttft: Samples,
    tpot: Samples,
    queue: Samples,
    latency: Samples,
    pub prefill_tokens: u64,
    pub output_tokens: u64,
    pub high_water: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Report {
    pub finished: usize,
    pub prefill_tokens: u64,
    pub output_tokens: u64,
    pub queue_peak: usize,
    pub ttft_samples: u64,
    pub tpot_samples: u64,
    pub ttft_us_p50: Option<u64>,
    pub ttft_us_p99: Option<u64>,
    pub tpot_us_p50: Option<u64>,
    pub tpot_us_p99: Option<u64>,
    pub queue_wait_us_p50: Option<u64>,
    pub queue_wait_us_p99: Option<u64>,
    pub latency_us_p50: Option<u64>,
    pub latency_us_p99: Option<u64>,
}

impl Metrics {
    pub fn token_gap(&mut self, elapsed_us: u64) {
        self.token_gaps(elapsed_us, 1);
    }
    pub fn token_gaps(&mut self, elapsed_us: u64, count: u64) {
        self.tpot.add(elapsed_us, count);
        self.output_tokens += count;
    }
    pub fn first_token(&mut self, arrival: u64, now: u64) {
        self.ttft.add(now - arrival, 1);
        self.output_tokens += 1;
    }
    pub fn queue_wait(&mut self, elapsed_us: u64) {
        self.queue.add(elapsed_us, 1);
    }
    pub fn completion(&mut self, elapsed_us: u64) {
        self.latency.add(elapsed_us, 1);
    }
    pub fn report(self, finished: usize) -> Report {
        Report {
            finished,
            prefill_tokens: self.prefill_tokens,
            output_tokens: self.output_tokens,
            queue_peak: self.high_water,
            ttft_samples: self.ttft.n,
            tpot_samples: self.tpot.n,
            ttft_us_p50: self.ttft.pct(50),
            ttft_us_p99: self.ttft.pct(99),
            tpot_us_p50: self.tpot.pct(50),
            tpot_us_p99: self.tpot.pct(99),
            queue_wait_us_p50: self.queue.pct(50),
            queue_wait_us_p99: self.queue.pct(99),
            latency_us_p50: self.latency.pct(50),
            latency_us_p99: self.latency.pct(99),
        }
    }
}
