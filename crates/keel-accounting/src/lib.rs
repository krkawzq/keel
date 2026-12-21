//! Bounded prefix history for application-defined partitions.
//!
//! `HistoryStore` measures complete pages. `HistorySession` adds optional
//! transactional observations when work can be queued, retried or cancelled.
mod config;
mod history;
mod journal;
mod session;
mod snapshot;

pub use config::{DomainLimits, HistoryConfig, HistoryLimits};
pub use history::{HistoryStats, UnknownDomain};
pub use keel_pages::{IndexSize, PageKey};
pub use session::{FrozenHistory, HistorySession, Observation, PromptChain, Stage};
pub use snapshot::{SnapshotConfig, SnapshotKey};

use history::History;
use keel_pages::topology::{Inline, PrefixTree};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashMap},
    hash::Hash,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

/// Per-domain timestamps share the range record's storage and lifetime.
type HistoryIndex<P> = PrefixTree<P, Inline<u64>>;

/// Milliseconds on a nondecreasing timeline shared by snapshots and their readers.
pub trait Clock {
    fn now_ms(&self) -> u64;
}

impl<F: Fn() -> u64> Clock for F {
    fn now_ms(&self) -> u64 {
        self()
    }
}

/// Anchor a monotonic runtime clock at the wall time of store creation.
pub struct SystemClock {
    epoch: u64,
    start: Instant,
    // Preserve the base clock mapping used for replay while fencing new
    // assignments against stamps written after the sampled source origin.
    floor: u64,
}

impl Default for SystemClock {
    fn default() -> Self {
        Self {
            epoch: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as u64,
            start: Instant::now(),
            floor: 0,
        }
    }
}

impl Clock for SystemClock {
    fn now_ms(&self) -> u64 {
        self.epoch
            .saturating_add(self.start.elapsed().as_millis() as u64)
            .max(self.floor)
    }
}

/// One partitioned prefix index per domain, under a shared capacity ceiling.
/// The default domain is selected explicitly with `None`. Unknown names fail.
pub struct HistoryStore<P, C = SystemClock> {
    config: HistoryConfig,
    domains: HashMap<String, usize>,
    history: Vec<History<P>>,
    usage: history::Usage,
    maintenance_cursor: usize,
    clock: C,
}

impl<P: Copy + Eq + Hash> HistoryStore<P> {
    pub fn new(config: HistoryConfig) -> Result<Self, String> {
        Self::with_clock(config, SystemClock::default())
    }
}

impl<P: Copy + Eq + Hash, C: Clock> HistoryStore<P, C> {
    pub fn with_clock(config: HistoryConfig, clock: C) -> Result<Self, String> {
        config.validate()?;
        let mut domains = HashMap::with_capacity(config.domains.len());
        let mut history = Vec::with_capacity(config.domains.len() + 1);
        history.push(History::new(None, config.limits.resolve(None)));
        for (name, overrides) in &config.domains {
            domains.insert(name.clone(), history.len());
            history.push(History::new(
                Some(name.clone()),
                config.limits.resolve(Some(overrides)),
            ));
        }
        Ok(Self {
            config,
            domains,
            history,
            usage: history::Usage::default(),
            maintenance_cursor: 0,
            clock,
        })
    }

    fn domain_id(&self, domain: Option<&str>) -> Result<usize, UnknownDomain> {
        match domain {
            None => Ok(0),
            Some(name) => self.domains.get(name).copied().ok_or(UnknownDomain),
        }
    }

    fn now(&self) -> u64 {
        self.clock.now_ms()
    }

    /// Current counters in stable name order, starting with the default domain.
    pub fn stats(&self) -> Vec<HistoryStats> {
        let pressure = self.over_limit();
        self.history
            .iter()
            .map(|h| h.report(&self.config.limits, pressure))
            .collect()
    }

    /// Count contiguous fresh pages without changing their age or LRU position.
    pub fn lookup(
        &self,
        domain: Option<&str>,
        partition: P,
        keys: &[PageKey],
    ) -> Result<u32, UnknownDomain> {
        Ok(self.history[self.domain_id(domain)?].lookup(partition, keys, self.now()))
    }

    /// Read and refresh in one index traversal. The result contains the
    /// prior fresh page count and whether the write was accepted.
    pub fn observe(
        &mut self,
        domain: Option<&str>,
        partition: P,
        keys: &[PageKey],
    ) -> Result<(u32, bool), UnknownDomain> {
        let id = self.domain_id(domain)?;
        let hit = self.apply(id, partition, keys.len(), |h, now| {
            let cutoff = now.saturating_sub(h.policy.ttl_ms);
            if let Some(j) = &mut h.journal {
                j.assign(partition, keys, now);
            }
            h.index.observe(partition, keys, now, |t| t >= cutoff)
        });
        Ok(match hit {
            Some(n) => (n, true),
            None => (self.history[id].lookup(partition, keys, self.now()), false),
        })
    }

    /// Assign the current time to the whole prefix. False indicates a skipped
    /// write under pressure. Successful writes still obey the eviction policy.
    pub fn publish(
        &mut self,
        domain: Option<&str>,
        partition: P,
        keys: &[PageKey],
    ) -> Result<bool, UnknownDomain> {
        let id = self.domain_id(domain)?;
        Ok(self.assign(id, partition, keys, None))
    }

    /// Publish a continuation only while the original prefix remains stored.
    /// An empty continuation never refreshes the base.
    pub fn extend(
        &mut self,
        domain: Option<&str>,
        partition: P,
        base: &[PageKey],
        extra: &[PageKey],
    ) -> Result<bool, UnknownDomain> {
        let id = self.domain_id(domain)?;
        Ok(self.append(id, partition, base, extra))
    }

    /// Trim one partition using an optional relative age cutoff in milliseconds.
    pub fn trim(
        &mut self,
        domain: Option<&str>,
        partition: P,
        limit: IndexSize,
        ttl_ms: Option<u64>,
    ) -> Result<IndexSize, UnknownDomain> {
        let id = self.domain_id(domain)?;
        let before = ttl_ms.map_or(0, |ttl| self.now().saturating_sub(ttl));
        Ok(self.change(id, |h| h.trim(partition, limit, before)))
    }

    /// Apply the same per-domain partition ceiling across every domain.
    pub fn trim_all(&mut self, partition: P, limit: IndexSize, ttl_ms: Option<u64>) -> IndexSize {
        let before = ttl_ms.map_or(0, |ttl| self.now().saturating_sub(ttl));
        let mut total = IndexSize::default();
        for id in 0..self.history.len() {
            let size = self.change(id, |h| h.trim(partition, limit, before));
            total.records = total.records.saturating_add(size.records);
            total.pages = total.pages.saturating_add(size.pages);
        }
        total
    }
}
