//! Merge periodic streams in virtual microseconds using one cursor per stream.
use serde::{Deserialize, Serialize};
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stream {
    pub tier: String,
    #[serde(default)]
    pub at_us: u64,
    #[serde(default)]
    pub interval_us: u64,
    pub count: u32,
    pub prompt: u32,
    #[serde(default)]
    pub cached: u32,
    pub output: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request {
    pub id: u64,
    pub tier: usize,
    pub arrival: u64,
    pub prompt: u32,
    /// Computation can reuse at most prompt - 1 rows before sampling.
    pub cached: u32,
    pub output: u32,
}

impl Request {
    pub fn remaining(&self) -> u32 {
        self.prompt.saturating_sub(self.cached).max(1)
    }
}

struct Cursor {
    next: Request,
    interval: u64,
    left: u32,
}

/// IDs follow stream declaration order, including when arrival times tie.
/// All arithmetic is checked before the first request is yielded.
pub struct Arrivals {
    cursors: Vec<Cursor>,
    due: BinaryHeap<Reverse<(u64, usize)>>,
    remaining: usize,
    last_us: u64,
}

impl Arrivals {
    pub fn new(tiers: &[&str], streams: &[Stream], page_tokens: u32) -> Result<Self, String> {
        if page_tokens == 0 || streams.is_empty() {
            return Err("expected a positive page length and at least one stream".into());
        }
        let mut names = HashMap::new();
        for (i, &name) in tiers.iter().enumerate() {
            if name.is_empty() || names.insert(name, i).is_some() {
                return Err(format!("empty or duplicate tier {name:?}"));
            }
        }
        let mut cursors = Vec::with_capacity(streams.len());
        let mut due = Vec::with_capacity(streams.len());
        let mut total = 0usize;
        let mut last_us = 0;
        for (i, s) in streams.iter().enumerate() {
            let tier = *names
                .get(s.tier.as_str())
                .ok_or_else(|| format!("undeclared tier {}", s.tier))?;
            if s.count == 0
                || s.prompt == 0
                || s.output == 0
                || s.cached > s.prompt
                || !s.cached.is_multiple_of(page_tokens)
            {
                return Err(format!("invalid stream {i} for {}", s.tier));
            }
            let end = s
                .interval_us
                .checked_mul(u64::from(s.count - 1))
                .and_then(|d| s.at_us.checked_add(d))
                .ok_or("arrival time overflow")?;
            last_us = last_us.max(end);
            let next = Request {
                id: total as u64,
                tier,
                arrival: s.at_us,
                prompt: s.prompt,
                cached: s.cached.min(s.prompt - 1),
                output: s.output,
            };
            total = total
                .checked_add(s.count as usize)
                .ok_or("request count overflow")?;
            cursors.push(Cursor {
                next,
                interval: s.interval_us,
                left: s.count,
            });
            due.push(Reverse((s.at_us, i)));
        }
        Ok(Self {
            cursors,
            due: due.into(),
            remaining: total,
            last_us,
        })
    }

    pub fn next_us(&self) -> Option<u64> {
        self.due.peek().map(|s| s.0.0)
    }
    pub fn last_us(&self) -> u64 {
        self.last_us
    }

    /// Consume a contiguous range of IDs from one simultaneous burst.
    pub fn next_burst(&mut self) -> Option<(Request, u32)> {
        self.take_due(u32::MAX)
    }

    fn take_due(&mut self, limit: u32) -> Option<(Request, u32)> {
        let Reverse((_, i)) = self.due.pop()?;
        let c = &mut self.cursors[i];
        let req = c.next;
        let n = if c.interval == 0 {
            c.left.min(limit)
        } else {
            1
        };
        self.remaining -= n as usize;
        c.left -= n;
        if c.left != 0 {
            c.next.id += u64::from(n);
            c.next.arrival += c.interval;
            self.due.push(Reverse((c.next.arrival, i)));
        }
        Some((req, n))
    }
}
impl Iterator for Arrivals {
    type Item = Request;
    fn next(&mut self) -> Option<Self::Item> {
        self.take_due(1).map(|(r, _)| r)
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}
impl ExactSizeIterator for Arrivals {}
impl std::iter::FusedIterator for Arrivals {}

/// Materialize small traces. Use Arrivals to stream large workloads.
pub fn workload(
    tiers: &[&str],
    streams: &[Stream],
    page_tokens: u32,
) -> Result<Vec<Request>, String> {
    let events = Arrivals::new(tiers, streams, page_tokens)?;
    let mut out = Vec::new();
    out.try_reserve_exact(events.len())
        .map_err(|e| format!("workload too large: {e}"))?;
    out.extend(events);
    Ok(out)
}
