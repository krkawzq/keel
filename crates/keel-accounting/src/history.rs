//! Each domain owns its retention clock and eviction order. The global
//! ceiling is enforced across domains by comparing their oldest records.
use super::*;
use keel_pages::IndexReclaim;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnknownDomain;

impl std::fmt::Display for UnknownDomain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("unknown history domain")
    }
}

impl std::error::Error for UnknownDomain {}

/// Page, record and memory counters. Pending fields are populated by sessions.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HistoryStats {
    pub domain: Option<String>,
    pub partitions: u64,
    pub records: u64,
    pub pages: u64,
    pub active_bytes: u64,
    pub allocated_bytes: u64,
    pub pending_bytes: u64,
    pub pending_requests: u64,
    pub max_pages: u64,
    pub max_records: u64,
    pub max_bytes: Option<u64>,
    pub expired_pages: u64,
    pub expired_records: u64,
    pub evicted_pages: u64,
    pub evicted_records: u64,
    pub trimmed_pages: u64,
    pub pressure_skips: u64,
    pub reclaim_pending: bool,
    pub global_pressure: bool,
    pub max_pending_bytes: u64,
    pub global_max_bytes: Option<u64>,
    pub continuation_skips: u64,
    pub prepared_chains: u64,
    pub local_chains: u64,
    pub restored_pages: u64,
    pub restored_bytes: u64,
    pub restore_ms: u64,
}

pub(super) struct History<P> {
    pub index: HistoryIndex<P>,
    pub journal: Option<journal::Journal<P>>,
    pub policy: config::Policy,
    pub stats: HistoryStats,
    pub(super) debt: Option<P>,
}

impl<P: Copy + Eq + Hash> History<P> {
    pub fn new(domain: Option<String>, policy: config::Policy) -> Self {
        Self {
            index: Default::default(),
            journal: None,
            policy,
            debt: None,
            stats: HistoryStats {
                domain,
                max_pages: policy.limit.pages,
                max_records: u64::from(policy.limit.records),
                max_bytes: (policy.bytes != usize::MAX).then_some(policy.bytes as u64),
                ..Default::default()
            },
        }
    }

    pub fn report(&self, config: &HistoryLimits, global_pressure: bool) -> HistoryStats {
        let size = self.index.size();
        HistoryStats {
            partitions: self.index.scope_count() as u64,
            reclaim_pending: self.pressured(),
            global_pressure,
            global_max_bytes: config.max_bytes.map(|n| n as u64),
            records: u64::from(size.records),
            pages: size.pages,
            active_bytes: self.index.active_bytes() as u64,
            allocated_bytes: self.index.memory() as u64,
            ..self.stats.clone()
        }
    }

    pub fn lookup(&self, partition: P, keys: &[PageKey], now: u64) -> u32 {
        let cutoff = now.saturating_sub(self.policy.ttl_ms);
        self.index.lookup(partition, keys, |stamp| stamp >= cutoff)
    }

    pub fn trim(&mut self, partition: P, limits: IndexSize, before: u64) -> IndexSize {
        let trimmed = self.index.trim(partition, limits, |t| t >= before);
        if let Some(j) = &mut self.journal {
            j.remove(Some(partition), trimmed);
        }
        self.stats.trimmed_pages += trimmed.pages;
        trimmed
    }

    fn count(&mut self, r: IndexReclaim) -> u32 {
        self.stats.evicted_pages += r.evicted.pages;
        self.stats.evicted_records += u64::from(r.evicted.records);
        self.stats.expired_pages += r.expired.pages;
        self.stats.expired_records += u64::from(r.expired.records);
        r.removed().records
    }

    fn reclaim(&mut self, now: u64, budget: &mut u32, partition: Option<P>) {
        let cutoff = now.saturating_sub(self.policy.retention_ms);
        if let Some(part) = self.debt.take().or(partition) {
            let r = self
                .index
                .trim_bounded(part, self.policy.scope_limit, *budget, |t| t >= cutoff);
            if r.more {
                self.debt = Some(part);
            }
            if let Some(j) = &mut self.journal {
                j.remove(Some(part), r.removed());
            }
            *budget -= self.count(r);
        }
        let r = self
            .index
            .sweep_bounded(self.policy.limit, self.policy.bytes, *budget, |t| {
                t >= cutoff
            });
        if let Some(j) = &mut self.journal {
            j.remove(None, r.removed());
        }
        *budget -= self.count(r);
    }

    fn pressured(&self) -> bool {
        let size = self.index.size();
        self.debt.is_some()
            || size.pages > self.policy.limit.pages
            || size.records > self.policy.limit.records
            || self.index.active_bytes() > self.policy.bytes
    }
}

/// Keep one eviction candidate per nonempty index. A hot domain can
/// reclaim across many other domains without scanning each of them.
#[derive(Default)]
pub(super) struct Usage {
    pages: u64,
    records: u64,
    bytes: usize,
    oldest: std::collections::BTreeSet<(u64, usize)>,
}

impl<P: Copy + Eq + Hash, C: Clock> HistoryStore<P, C> {
    pub(super) fn change<T>(&mut self, id: usize, edit: impl FnOnce(&mut History<P>) -> T) -> T {
        let h = &mut self.history[id];
        let before = h.index.size();
        let bytes = h.index.active_bytes();
        let tail = h.index.oldest().map(|(_, stamp)| stamp);
        let result = edit(h);
        let after = h.index.size();
        let next = h.index.oldest().map(|(_, stamp)| stamp);
        let usage = &mut self.usage;
        usage.pages = usage.pages - before.pages + after.pages;
        usage.records = usage.records - u64::from(before.records) + u64::from(after.records);
        usage.bytes = usage.bytes - bytes + h.index.active_bytes();
        if tail != next {
            if let Some(t) = tail {
                usage.oldest.remove(&(t, id));
            }
            if let Some(t) = next {
                usage.oldest.insert((t, id));
            }
        }
        result
    }

    pub(super) fn over_limit(&self) -> bool {
        let limit = &self.config.limits;
        self.usage.pages > limit.max_pages
            || self.usage.records > u64::from(limit.max_records)
            || limit
                .max_bytes
                .is_some_and(|bound| self.usage.bytes > bound)
    }

    fn reclaim_global(&mut self, budget: &mut u32) {
        while *budget > 0 && self.over_limit() {
            let Some(&(_, id)) = self.usage.oldest.first() else {
                break;
            };
            *budget -= self.change(id, |h| {
                let r = h
                    .index
                    .sweep_bounded(IndexSize::default(), usize::MAX, 1, |_| true);
                if let Some(j) = &mut h.journal {
                    j.remove(None, r.removed());
                }
                h.count(r)
            });
        }
    }

    pub(super) fn append(
        &mut self,
        domain: usize,
        partition: P,
        base: &[PageKey],
        extra: &[PageKey],
    ) -> bool {
        if extra.is_empty() {
            return false;
        }
        let mut keys = Vec::with_capacity(base.len() + extra.len());
        keys.extend_from_slice(base);
        keys.extend_from_slice(extra);
        self.assign(domain, partition, &keys, Some(base.len()))
    }

    pub(super) fn assign(
        &mut self,
        domain: usize,
        partition: P,
        keys: &[PageKey],
        base: Option<usize>,
    ) -> bool {
        self.apply(domain, partition, keys.len(), |h, now| {
            if let Some(n) = base
                && h.index.lookup(partition, &keys[..n], |_| true) as usize != n
            {
                h.stats.continuation_skips += 1;
                return false;
            }
            h.index.assign(partition, keys, now);
            if let Some(j) = &mut h.journal {
                j.assign(partition, keys, now);
            }
            true
        })
        .unwrap_or(false)
    }

    pub(super) fn apply<T>(
        &mut self,
        domain: usize,
        partition: P,
        pages: usize,
        update: impl FnOnce(&mut History<P>, u64) -> T,
    ) -> Option<T> {
        let now = self.now();
        let mut budget = self.config.limits.reclaim_budget;
        if self.history[domain].pressured() || self.over_limit() {
            self.change(domain, |h| h.reclaim(now, &mut budget, None));
            self.reclaim_global(&mut budget);
        }
        let policy = self.history[domain].policy;
        if self.history[domain].pressured()
            || self.over_limit()
            || pages as u64 > policy.scope_limit.pages.min(policy.limit.pages)
            || pages > u32::MAX as usize
        {
            self.history[domain].stats.pressure_skips += 1;
            return None;
        }
        let result = self.change(domain, |h| {
            let updated = update(h, now);
            h.reclaim(now, &mut budget, Some(partition));
            updated
        });
        self.reclaim_global(&mut budget);
        Some(result)
    }

    /// Drain deferred reclaim work off the event loop so a saved index
    /// always fits the same record and page budgets on restart.
    pub(super) fn settle_limits(&mut self) {
        let now = self.now();
        for id in 0..self.history.len() {
            let mut unlimited = u32::MAX;
            self.change(id, |h| h.reclaim(now, &mut unlimited, None));
        }
        let mut unlimited = u32::MAX;
        self.reclaim_global(&mut unlimited);
    }

    /// Run one bounded pass in round-robin order.
    pub fn maintain(&mut self) {
        let mut budget = self.config.limits.reclaim_budget;
        let now = self.now();
        for _ in 0..self.history.len() {
            let i = self.maintenance_cursor;
            self.maintenance_cursor = (i + 1) % self.history.len();
            self.change(i, |h| h.reclaim(now, &mut budget, None));
            if budget == 0 {
                break;
            }
        }
        self.reclaim_global(&mut budget);
    }
}
