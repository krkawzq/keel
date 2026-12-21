//! Equivalent cached and prompt lengths share a queue with FIFO ties.
use super::*;
use std::collections::{BTreeSet, VecDeque};

type Shape = (u32, u32);
struct Burst {
    head: Request,
    count: usize,
}

#[derive(Default)]
pub(super) struct Pending {
    by_shape: BTreeMap<Shape, VecDeque<Burst>>,
    heads: BTreeSet<(u64, u64, Shape)>,
    pub len: usize,
    pub bytes: usize,
    pub work: u64,
}

fn payload(r: &Request, page: u32) -> usize {
    // Tokens and physical full-page keys. Optional reporting keys have
    // no role in resource accounting.
    r.prompt as usize * 4 + (r.prompt / page) as usize * 16
}

impl Pending {
    fn push(&mut self, head: Request, count: usize, page: u32) {
        if count == 0 {
            return;
        }
        let key = (head.prompt, head.cached);
        let queue = self.by_shape.entry(key).or_default();
        if queue.is_empty() {
            self.heads.insert((head.arrival, head.id, key));
        }
        queue.push_back(Burst { head, count });
        self.len += count;
        self.work += count as u64 * u64::from(head.remaining());
        self.bytes += count * payload(&head, page);
    }

    pub fn pop(&mut self, key: Shape, page: u32) -> Request {
        let queue = self.by_shape.get_mut(&key).unwrap();
        let burst = queue.front_mut().unwrap();
        let req = burst.head;
        self.heads.remove(&(req.arrival, req.id, key));
        burst.head.id += 1;
        burst.count -= 1;
        if burst.count == 0 {
            queue.pop_front();
        }
        if let Some(b) = queue.front() {
            self.heads.insert((b.head.arrival, b.head.id, key));
        } else {
            self.by_shape.remove(&key);
        }
        self.len -= 1;
        self.bytes -= payload(&req, page);
        self.work -= u64::from(req.remaining());
        req
    }

    fn expire(&mut self, now: u64, limit: u64, page: u32) -> usize {
        let mut expired = 0;
        while let Some(&(at, id, key)) = self.heads.first() {
            if now - at < limit {
                break;
            }
            self.heads.remove(&(at, id, key));
            let queue = self.by_shape.get_mut(&key).unwrap();
            let Burst { head, count } = queue.pop_front().unwrap();
            if let Some(b) = queue.front() {
                self.heads.insert((b.head.arrival, b.head.id, key));
            } else {
                self.by_shape.remove(&key);
            }
            expired += count;
            self.len -= count;
            self.bytes -= payload(&head, page) * count;
            self.work -= u64::from(head.remaining()) * count as u64;
        }
        expired
    }

    pub fn work_ns(&self, curve: keel_scheduling::PrefillCost) -> u64 {
        self.by_shape
            .iter()
            .fold(0u64, |sum, (&(prompt, cached), bursts)| {
                let count = bursts.iter().map(|b| b.count as u64).sum::<u64>();
                sum.saturating_add(
                    curve
                        .work_ns(u64::from(cached), prompt.saturating_sub(cached).max(1))
                        .saturating_mul(count),
                )
            })
    }
    pub fn best_ranked(
        &self,
        group: &keel_qos::GroupConfig,
        now: u64,
        curve: keel_scheduling::PrefillCost,
        step_ns: u64,
        allows: impl Fn(u32) -> bool,
    ) -> Option<(Shape, (i128, std::cmp::Reverse<u64>), u64)> {
        self.by_shape
            .iter()
            .filter(|((prompt, _), _)| allows(*prompt))
            .map(|(&shape, q)| {
                let r = q[0].head;
                let rank = group.prefill_rank(
                    curve.work_ns(u64::from(r.cached), r.remaining()),
                    Duration::from_micros(now - r.arrival),
                    step_ns,
                );
                (shape, rank, r.id)
            })
            .min_by_key(|&(_, rank, id)| (rank, id))
    }

    pub fn best(
        &self,
        group: &keel_qos::GroupConfig,
        now: u64,
        curve: keel_scheduling::PrefillCost,
        step_ns: u64,
        allows: impl Fn(u32) -> bool,
    ) -> Option<Shape> {
        self.best_ranked(group, now, curve, step_ns, allows)
            .map(|(shape, ..)| shape)
    }
}

pub(super) struct Lane {
    pub demand: Demand,
    pub p: Pending,
    pub d: BTreeMap<(u64, u64), (Request, u64)>,
    waits: BTreeSet<(u64, (u64, u64))>,
    limit: Option<u64>,
    stage: Option<u64>,
    pub peak_handoffs: u32,
    pub expired_p: usize,
    pub expired_d: usize,
    pub rejected: usize,
    pub work_in: usize,
    pub directive: PrefillRequestDirective,
    pub metrics: Metrics,
    pub done: usize,
}

impl Lane {
    pub fn new(s: &Scenario, g: &keel_qos::GroupConfig) -> Self {
        Self {
            demand: Demand {
                tier: TierId::new(&g.tier),
                ..Default::default()
            },
            p: Pending::default(),
            d: BTreeMap::new(),
            waits: BTreeSet::new(),
            limit: g.max_queue_wait_ms.map(|v| v.saturating_mul(1000)),
            stage: (s.queue_timeout_us > 0).then_some(s.queue_timeout_us),
            peak_handoffs: 0,
            expired_p: 0,
            expired_d: 0,
            rejected: 0,
            work_in: 0,
            done: 0,
            metrics: Metrics::default(),
            directive: PrefillRequestDirective {
                group: s.qos.budget(&g.tier),
                ..Default::default()
            },
        }
    }
    pub fn oldest(&self) -> Option<u64> {
        self.p
            .heads
            .first()
            .map(|h| h.0)
            .into_iter()
            .chain(self.waits.first().map(|h| h.0))
            .min()
    }
    pub fn terminal(&self) -> usize {
        self.done + self.expired_p + self.expired_d + self.rejected
    }
    pub fn deadline(&self) -> Option<u64> {
        let first = self.oldest()?;
        let stage_start = self
            .p
            .heads
            .first()
            .map(|h| h.0)
            .into_iter()
            .chain(self.d.first_key_value().map(|(k, _)| k.0))
            .min()?;
        self.limit
            .and_then(|v| first.checked_add(v))
            .into_iter()
            .chain(self.stage.and_then(|v| stage_start.checked_add(v)))
            .min()
    }

    pub fn expire(&mut self, now: u64, page: u32) {
        if let Some(limit) = self.limit.into_iter().chain(self.stage).min() {
            self.expired_p += self.p.expire(now, limit, page);
        }
        // Stage order and cumulative wait order can disagree after
        // different amounts of Prefill work. Retire from both indices.
        if let Some(limit) = self.limit {
            while let Some(&(since, key)) = self.waits.first()
                && now - since >= limit
            {
                self.waits.pop_first();
                self.d.remove(&key);
                self.expired_d += 1;
            }
        }
        if let Some(limit) = self.stage {
            while let Some((&key, &(_, since))) = self.d.first_key_value()
                && now - key.0 >= limit
            {
                self.d.pop_first();
                self.waits.remove(&(since, key));
                self.expired_d += 1;
            }
        }
    }
    pub fn handoff(&mut self, r: Request, at: u64, wait: u64) {
        let key = (at, r.id);
        // Effective start excludes computation, preserving only time in queues.
        let since = at - wait;
        self.demand.unbound_prefills -= 1;
        self.d.insert(key, (r, since));
        self.waits.insert((since, key));
    }
    pub fn start_decode(&mut self, window: usize, now: u64) -> Option<Request> {
        // The router prioritizes remaining time before cumulative age.
        let (&key, &(r, since)) = self.d.iter().take(window).min_by_key(|(k, (_, start))| {
            let stage = self.stage.map_or(u64::MAX, |v| k.0.saturating_add(v));
            let cumulative = self.limit.map_or(u64::MAX, |v| start.saturating_add(v));
            (stage.min(cumulative), *start, **k)
        })?;
        self.d.remove(&key);
        self.waits.remove(&(since, key));
        self.metrics.queue_wait(now - since);
        self.metrics.first_token(r.arrival, now);
        Some(r)
    }
}

pub(super) fn enqueue(s: &Scenario, lanes: &mut [Lane], req: Request, n: usize) {
    let mut slots = s.max_prefill_queue_requests.unwrap_or(u32::MAX as usize);
    let mut bytes = s.max_prefill_queue_bytes.unwrap_or(usize::MAX);
    let own = s.qos.groups[req.tier].queue;
    for (i, l) in lanes.iter().enumerate() {
        let q = s.qos.groups[i].queue;
        let other = i != req.tier;
        slots = slots.saturating_sub(if other {
            l.p.len.max(q.reserve_requests)
        } else {
            l.p.len
        });
        bytes = bytes.saturating_sub(if other {
            l.p.bytes.max(q.reserve_bytes)
        } else {
            l.p.bytes
        });
    }
    let lane = &mut lanes[req.tier];
    slots = slots.min(
        own.max_requests
            .unwrap_or(usize::MAX)
            .saturating_sub(lane.p.len),
    );
    bytes = bytes.min(
        own.max_bytes
            .unwrap_or(usize::MAX)
            .saturating_sub(lane.p.bytes),
    );
    let accepted = n.min(slots).min(bytes / payload(&req, s.page_tokens));
    lane.work_in += n;
    lane.rejected += n - accepted;
    lane.p.push(req, accepted, s.page_tokens);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grouped_frontiers_match_full_ranking_after_bypass_and_expiry() {
        for context_ns_per_128k in [0, 60000] {
            let curve = keel_scheduling::PrefillCost {
                base_ns: 10000,
                context_ns_per_128k,
            };
            let group = keel_qos::GroupConfig::default();
            let mut pending = Pending::default();
            let mut reference = Vec::new();
            for id in 0..300 {
                let r = Request {
                    id,
                    arrival: id * 10,
                    tier: 0,
                    prompt: 128 * (1 + ((id * 17) % 5) as u32),
                    cached: 64 * ((id / 3) % 2) as u32,
                    output: 2,
                };
                reference.push(r);
                pending.push(r, 1, 64);
            }
            for i in 0..400 {
                let now = 3000 + i * 19;
                let cap = (1 + (i % 5) as u32) * 128;
                pending.expire(now, 6000, 64);
                reference.retain(|r| now - r.arrival < 6000);
                let expected = reference
                    .iter()
                    .enumerate()
                    .filter(|(_, r)| r.prompt <= cap)
                    .min_by_key(|(_, r)| {
                        group.prefill_rank(
                            curve.work_ns(u64::from(r.cached), r.remaining()),
                            Duration::from_micros(now - r.arrival),
                            1_000_000,
                        )
                    })
                    .map(|(i, _)| i);
                let actual = pending
                    .best(&group, now, curve, 1_000_000, |n| n <= cap)
                    .map(|key| pending.pop(key, 64));
                assert_eq!(actual, expected.map(|idx| reference.remove(idx)));
                assert_eq!(pending.len, reference.len());
            }
            assert_eq!((pending.len, pending.bytes, pending.work), (0, 0, 0));
        }
    }
}
